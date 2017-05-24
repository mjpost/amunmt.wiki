AMUNMT Code Walk-Through
========================

All file references are relative to `src/amun`. This walk-through expands on and updates [Philipp Koehn's](http://www.statmt.org/jhu/?n=NMTWinterSchool.AmuNMT).

The entry point for the code is `common/decoder_main.cpp`. The decoder iterates over lines from the input source, assembling them into batches that are then dispatched to the thread pool:

      while (maxiBatch->size()) {
        SentencesPtr miniBatch = maxiBatch->NextMiniBatch(miniSize);
        god.GetThreadPool().enqueue(
            [&god,miniBatch]{ return TranslationTaskAndOutput(god, miniBatch); }
            );
      }
