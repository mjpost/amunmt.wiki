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

