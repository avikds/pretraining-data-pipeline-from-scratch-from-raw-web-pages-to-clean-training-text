# Pretraining Data Pipeline from Scratch: From Raw Web Pages to Clean Training Text

A language model learns whatever its training text contains, so the text has to be prepared before any training starts. This project builds that preparation step by step, in plain Python and NumPy, on a small synthetic web that is generated from a seed: 300 pages with navigation bars, cookie banners, scripts, styles and HTML entities, written in English, Spanish-like and German-like text, with e-mail addresses, phone numbers and IP addresses, pages of keyword stuffing, pages of symbols or encoded data, empty pages, link lists, and articles republished with small edits. You write the HTML-to-text extraction, a character n-gram language model with smoothing and a language identifier built on it, masking of personal data, rule-based quality filters, a hashed-feature quality classifier with a threshold chosen from precision and recall, removal of lines that repeat across the crawl, and near-duplicate detection with word shingles, MinHash signatures, locality-sensitive hashing and union-find. The last step joins everything into one pipeline that reports what each stage removed. The final script runs the pipeline on the crawl, prints the fate of every kind of page, and then trains the same n-gram model on the text after each stage and measures it in bits per character on clean held-out articles. With the default seed, 138 of the 300 pages are kept, and the score falls at every stage: from 1.720 bits per character for a model trained on the raw page source, to 1.210 after extraction, to 1.116 for the model trained on the cleaned text, which equals to three decimals the score of a model trained on the generator's own clean articles.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** html_to_text
- [x] **2.** CharLM
- [x] **3.** identify_language
- [x] **4.** mask_pii
- [x] **5.** quality_rules
- [x] **6.** hashed_features
- [x] **7.** QualityModel
- [x] **8.** threshold_report
- [x] **9.** dedup_lines
- [x] **10.** word_shingles
- [x] **11.** minhash_signature
- [x] **12.** lsh_candidates
- [x] **13.** cluster_duplicates
- [x] **14.** run_pipeline

## Results

```
[1] the crawl: 300 pages, 589422 characters of page source
    made by the generator: 132 article, 9 blob, 42 copy, 48 foreign, 30 spam, 12 stub, 12 symbols, 15 teaser
    page 0 is 1714 characters of source; its extracted text has 10 lines, starting with
      | Northfield Daily
      | Home | News | Weather | About | Contact
      | We use cookies to improve your experience on this site. OK
      | After the tree, that empty weather finished the simple tree suddenly
      | Our common museum examined the company without the curious storm. After the harvest, their...

[2] language identification: one CharLM of order 3 per language, each trained on 40 sentences
    bits per character of 10 new de sentences under each model:  de  1.98  en  6.21  es  6.93
    bits per character of 10 new en sentences under each model:  de  6.31  en  2.76  es  6.48
    bits per character of 10 new es sentences under each model:  de  6.84  en  6.10  es  2.19

[3] quality classifier: trained on 102 labelled pages, threshold chosen on 102 other labelled pages
    threshold   precision   recall   kept
       -0.007       0.934    1.000   0.892
        0.193       0.934    1.000   0.892
        0.393       0.955    1.000   0.873   <- lowest threshold with precision >= 0.95
        0.593       0.977    1.000   0.853
        0.793       0.988    1.000   0.843
        0.993       1.000    0.906   0.755
        1.193       1.000    0.259   0.216

[4] the pipeline, stage by stage
    extraction and repeated lines: 1708 lines removed from 300 pages
    stage                        removed   left
    nothing left on the page           4    296
    quality rules                     44    252
    language is not en                48    204
    quality classifier                24    180
    near-duplicates                   42    138
    pages that broke each rule: word_count 8, mean_word_length 21, ellipsis_lines 15, alphabetic_words 13
    personal data masked: 51 email, 39 ip, 51 phone
    near-duplicates: LSH proposed 84 of the 16110 possible pairs of 180 pages

    what happened to each kind of page (rows: what the generator made; columns: the stage that removed it)
                         empty           rules        language      classifier  near_duplicate            kept
    article                  0               0               0               0               8             124
    blob                     0               9               0               0               0               0
    copy                     0               0               0               0              34               8
    foreign                  0               0              48               0               0               0
    spam                     0               0               0              24               0               6
    stub                     4               8               0               0               0               0
    symbols                  0              12               0               0               0               0
    teaser                   0              15               0               0               0               0
    the classifier on this crawl, checked against the generator: precision 0.967, recall 1.000, kept 0.882 of the 204 pages that reached it

[5] CharLM of order 5 trained on each corpus, scored on 37837 characters of held-out clean articles
    training text                      pages  characters  bits per character
    raw page source                      300      589721              1.7196
    extracted text                       300      317063              1.2102
    + repeated lines removed             296      250485              1.1662
    + quality rules                      252      226584              1.1588
    + one language                       204      184445              1.1355
    + quality classifier                 180      168173              1.1309
    + near-duplicates removed            138      128014              1.1163
    the generator's clean articles       132      118813              1.1163
    raw page source 1.7196 -> cleaned text 1.1163 bits per character: 0.6033 lower, with 22% of the characters
    largest single gain: 0.5094 at 'extracted text'; smallest: 0.0046 at 'quality classifier'
    cleaned text minus the generator's own clean articles: -0.0001 bits per character
```
