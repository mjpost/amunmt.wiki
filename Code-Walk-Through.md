AMUNMT Code Walk-Through
========================

All file references are relative to `src/amun`. This walk-through expands on and updates [Philipp Koehn's](http://www.statmt.org/jhu/?n=NMTWinterSchool.AmuNMT).

The entry point for the code is `common/decoder_main.cpp`. The decoder iterates over lines from the input source

    while (std::getline(god.GetInputStream(), line)) {

assembling them into batches that are then dispatched to the thread pool.

      maxiBatch->push_back(SentencePtr(new Sentence(god, lineNum++, line)));
      if (maxiBatch->size() >= maxiSize) {
        maxiBatch->SortByLength();

        while (maxiBatch->size()) {
          SentencesPtr miniBatch = maxiBatch->NextMiniBatch(miniSize);
          god.GetThreadPool().enqueue(
              [&god,miniBatch]{ return TranslationTaskAndOutput(god, miniBatch); }
              );
        }

Each miniBatch comprises multiple Sentence objects, which are constructed from the input lines in `common/sentence.cpp`. The Sentence constructor optionally applies BPE:

    Sentence::Sentence(const God &god, size_t lineNum, const std::vector<std::string>& words)
      : lineNum_(lineNum) {
        auto processed = god.Preprocess(0, words);
        words_.push_back(god.GetSourceVocab(i++)(processed));                                           
    }

via the call to `god.Preprocess()`, which applies any registered preprocessors. Currently, the only such preprocessor is BPE, an optional preprocessor, located at `common/processor/bpe.cpp`. These words are then mapped to integers using the `Vocab::operator()` call in `common/vocab.cpp`. (Note that the presence of BPE implies that the output vector `processed` can be of a different (longer) length than the input vector `words`, which suggests that preprocessing may not be as abstract an item as the class structure suggests.)

AMUNMT permits multiple source-side vocabularies which are mapped to tab-delimited sentences. These are not separate factors (though that's a [feature request](https://github.com/amunmt/amunmt/issues/14)), as one might have expected, but are different distinct inputs with different source-side vocabularies that all share however the same output vocabulary. This is what the `i++` index is doing in the call above.

I now turn to describing how the model is instantiated on a CPU, skipping some scheduling details for later.

## Translating a single sentence (CPU)

In this section we largely ignore complexities like beam search in favor of plowing directly through to obtaining the single-best translation without search.

Search is initiated for each sentence at `Search::Process()' which is found in `search/search.cpp`. There is some variable initialization followed by four main function calls:

    std::shared_ptr<Histories> histories(new Histories(god, sentences));

    size_t batchSize = sentences.size();
    size_t numScorers = scorers_.size();

    Beam prevHyps(batchSize, HypothesisPtr(new Hypothesis()));
    States states = NewStates();

    // calc                                                                                            
    PreProcess(god, sentences, histories, prevHyps);
    Encode(sentences, states);
    Decode(god, sentences, states, histories, prevHyps);
    PostProcess();

### 1. Preprocessing

Calls `Search::PreProcess()` which takes:

- god (const)
- sentences (const)
- histories
- beam

It then initializes the histories and beams, writing to the parameter (passed by reference).

Optionally does softmax filtering.

### 2. Encoding

`Search::Encode()` is short but does a lot:

    for (size_t i = 0; i < scorers_.size(); i++) {
      Scorer &scorer = *scorers_[i];
      scorer.SetSource(sentences);

      scorer.BeginSentenceState(*states[i], sentences.size());
    }

When decoding with multiple inputs, multiple scorers are used, one per input, so this code starts by iterating over all of them. (In fact, this ability to decode multiple inputs adds considerable complexity throughout the code). The set of scorers is obtained in the `Search` constructor via a call to `god.GetScorers(deviceInfo_)`, where `deviceInfo_` is of type `DeviceType`, set in `common/types.h`, and indicates whether a CPU or GPU device is being used. Here, I will begin by walking through the CPU device type because it is easier to understand.

The `Scorer` interface is defined in `common/scorer.h` and includes a number of generic API calls:

- `Decode(...)`
- `BeginSentenceState(...)`
- `AssembleBeamState(...)`
- `SetSource(...)`
- `Filter(...)`
- `NewState()`
- `GetVocabSize()`
- `CleanupAfterSentence()`
- `GetProbs()`

The CPU scorer `EncoderDecoder` inherits from this and is defined in `cpu/decoder/encoder_decoder.h`. So, returning to `Search::Encode()`, the call to `scorer.SetSource(sentence)` triggers `EncoderDecoder::SetSource(sentence)`. This function contains a single call:

    encoder_->GetContext(sources.at(0)->GetWords(tab_),
                          SourceContext_);

`sources` is a `Sentences` object, which is a group of the sentences in the batch, so this grabs the first sentence in the batch. But recall that each input segment or sentence can actually be a group of tab-delimited ones (even if this is uncommon); therefore, `tab_` indexes into the requested one of these models, using the value of `tab_` set in the `Scorer` constructor. `SourceContext_` is an `mblas::Matrix` object that is passed by reference. It is going to be filled in by the callee.

We now have to chase down the encoder implementation. For CPUs, this is defined in `cpu/dl4mt/encoder.cpp`, and mainly comprises two private member classes: `Embeddings`, and `RNN`, the latter of which is used to encode both the forward and backward RNN over the input representation. In that file, `CPU::Encoder::GetContext()` does the following:

-  Resizes the embedding matrix:

       context.resize(words.size(),
         forwardRnn_.GetStateLength()
         + backwardRnn_.GetStateLength());

   `words.size()` is the length of the sentence. Referring to the visual imagery of neural nets, there is a column for each word in the sentence. The height of each of these columns is the sum of the RNN state lengths, which are the sizes of the underlying GRU units, found in `cpu/dl4mt/gru.cpp`:

       return w_.U_.rows();

-  Looks up the embedding for each of the words

       for(auto& w : words) {
         embeddedWords.emplace_back();
         mblas::Matrix &embed = embeddedWords.back();
         embeddings_.Lookup(embed, w);
       }

   where `embeddings_` is of type `Embeddings` defined (and implemented; curse C++) in `cpu/dl4mt/encoder.h`. The `Lookup` function definition:

       // Weights::Embeddings w_
       void Lookup(mblas::Matrix& Row, size_t i) {
         size_t len = w_.E_.columns();
         if(i < w_.E_.rows())
           Row = blaze::submatrix(w_.E_, i, 0, 1, len);
         else
           Row = blaze::submatrix(w_.E_, 1, 0, 1, len); // UNK                                      
       }

   It seems that the conditional here may be redundant, because the earlier call to `Vocab::operator[]` has already mapped out-of-vocabulary words to `UNK_ID` (=1).

   `blaze::submatrix(matrix, row, col, m, n)` is [defined as follows](https://bitbucket.org/blaze-lib/blaze/wiki/Submatrices) and returns the slice of the matrix whose upper-left corner is at (row, col) and which is of size (m, n). So this function looks up the embedding of the specified word or, if not found, of the unknown word, which is defined to be in row 1, and from this we can infer that the embedding matrix stores vocabulary embeddings row-wise (word i is in row i).

-  Runs the forward and backward RNNs:

       forwardRnn_.GetContext(embeddedWords.cbegin(),
           embeddedWords.cend(),
           context, false);
       backwardRnn_.GetContext(embeddedWords.crbegin(),
           embeddedWords.crend(),
           context, true);

   Recall that the `RNN` class is also defined in `cpu/dl4mt/encoder.h`. `GetContext()` initializes the decoder state and then runs either forward or backward (this is determined by the fourth argument, `bool invert`). Note that the third argument, `context`, is passed by reference, and is updated iteratively.

### 3. Decoding




### 4. Postprocessing

Loading Nematus Models
--------------

All parameters have a prefix. The embeddings layers are named `Wemb` for the first factor (i.e., the word, or when there are no factors) and `WembX` for the remaining factors, for X in {1..F}.

These are loaded in `{cpu,gpu}/dl4mt/model.cpp`

Adding Beam Search
------------------


Scheduling
----------