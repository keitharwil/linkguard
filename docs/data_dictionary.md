# Data Dictionary — UCI PhiUSIIL Phishing URL Dataset (ID 967)

> **Academic URL-only prototype — does not fetch webpages; cannot detect compromised legitimate domains.**
> All counts and statistics in this document come directly from [audit_report.json](../backend/artifacts/audit_report.json), generated offline by [audit.py](../ml/audit.py) from `ml/data/phiusiil_raw.csv` (gitignored).

## 1. Attribution & License

- **Dataset:** PhiUSIIL Phishing URL (Website)
- **Source:** UCI Machine Learning Repository, Dataset ID **967** (`fetch_ucirepo(id=967)` via `ucimlrepo==0.0.7`)
- **Authors:** Arvind Prasad and Shalini Chandra (2023)
- **Citation:** Prasad, A., & Chandra, S. (2023). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* **Computers & Security**. DOI: `10.1016/j.cose.2023.103545`
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Offline safety guarantee:** Neither `ml/download_data.py` nor `ml/audit.py` ever fetches, pings, curls, or opens any URL listed inside the dataset. Offline registered-domain parsing uses `tldextract.TLDExtract(suffix_list_urls=())` (bundled Public Suffix List, zero network I/O).

## 2. Dataset Overview & Target Polarity

| Property | Value (from `audit_report.json`) |
| --- | ---: |
| Total rows | **235,795** |
| Total columns | **55** |
| Raw CSV file size | **56,462,634 bytes** (53.85 MB) |
| Total missing cells | **0** (0 rows with any missing value; all 55 columns complete) |
| Exact duplicate rows | **0** |
| Unique exact / normalized (`strip + lower`) URLs | **235,370** (425 duplicate URL rows beyond first; 0 conflicting labels) |
| Unique `Domain` column values (lowercased) | **220,086** (15,709 duplicate rows; 5,526 domains appear >1×; **54** appear in both classes) |
| Unique registered domains (`eTLD+1`, offline) | **175,509** (60,286 duplicate rows; 6,013 appear >1×; **120** appear in both classes) |

### Target Label Inversion Warning (`is_phishing = 1 - label`)

In the raw PhiUSIIL dataset, the target polarity is **inverted** relative to standard phishing-detection convention:

| Raw `label` | Derived `is_phishing` (`1 - label`) | Meaning | Row Count | Share |
| :---: | :---: | --- | ---: | ---: |
| `1` | `0` | Legitimate | **134,850** | **57.1895%** |
| `0` | `1` | Phishing | **100,945** | **42.8105%** |

Empirical polarity check from independent features (`audit_report.json`):

| Indicator | `label = 0` (Phishing) | `label = 1` (Legitimate) |
| --- | ---: | ---: |
| `IsHTTPS` (mean) | `0.492238` | `1.0` |
| `IsDomainIP` (mean) | `0.00632` | `0.0` |
| `URLSimilarityIndex` (mean) | `49.616973` | `100.0` |
| `HasCopyrightInfo` (mean) | `0.057338` | `0.808239` |
| `HasSocialNet` (mean) | `0.005062` | `0.794557` |
| `URLLength` (median) | `34.0` | `26.0` |

## 3. Why Key Columns Are Excluded

### `FILENAME` (excluded; absent in `ucimlrepo` payload)
- The standalone CSV ZIP archive of PhiUSIIL includes a 56th identifier column `FILENAME` (arbitrary scrape filename). The official `ucimlrepo` ID 967 table returns **55 columns** without `FILENAME`. Whenever present in manual CSV downloads, `FILENAME` **must be dropped** because it is a dataset artifact with zero predictive meaning for real-world URLs.

### `URLSimilarityIndex` (excluded — proven target leakage)
`URLSimilarityIndex` is computed by comparing a URL against PhiUSIIL's reference index of legitimate URLs. In the dataset, **every single legitimate row scores exactly `100.0`**, while **99.2214%** of phishing rows score strictly below `100.0`:

| Statistic | `label = 1` (Legitimate) | `label = 0` (Phishing) |
| --- | ---: | ---: |
| Count | 134,850 | 100,945 |
| Min | `100.0` | `0.155574` |
| 1st / 5th percentile | `100.0` / `100.0` | `5.068216` / `11.025079` |
| 25th / Median / 75th | `100.0` / `100.0` / `100.0` | `32.120613` / `51.419332` / `67.251462` |
| 95th / 99th percentile | `100.0` / `100.0` | `83.471074` / `93.741497` |
| Max | `100.0` | `100.0` |
| Mean (Std) | `100.0` (`0.0`) | `49.616973` (`22.572082`) |
| Rows `== 100.0` | **134,850 (100.0%)** | **786 (0.7786%)** |
| Rows `< 100.0` | **0 (0.0%)** | **100,159 (99.2214%)** |

Histogram bucket counts (`audit_report.json`):

| Range | `label = 1` (Legitimate) | `label = 0` (Phishing) |
| --- | ---: | ---: |
| `[0, 20)` | 0 | 12,658 |
| `[20, 40)` | 0 | 22,270 |
| `[40, 60)` | 0 | 28,374 |
| `[60, 80)` | 0 | 29,516 |
| `[80, 100)` | 0 | 7,341 |
| `== 100` | 134,850 | 786 |

A trivial one-line rule (`predict label=1 iff URLSimilarityIndex == 100.0`) yields:
- **Accuracy:** `0.996667` (99.67%)
- **TP:** `134,850` | **FP:** `786` | **TN:** `100,159` | **FN:** `0`
- **Precision (legitimate):** `0.994205` | **Recall (legitimate):** `1.0` | **F1 (legitimate):** `0.997094`

Using `URLSimilarityIndex` would produce artificially inflated benchmark scores and fail on unseen URLs at inference time.

### Webpage / HTML / DOM Columns (29 columns — excluded)
LinkGuard PH is strictly an **offline URL-string lexical scanner**. Fetching live URLs during scanning would introduce SSRF risks, latency, exposure to live malware/exploits, and failures on dead or cloaked phishing pages. All 29 HTML/DOM/fetch-dependent columns are excluded from modeling.

### Raw String Columns (`URL`, `Domain`, `TLD` — not raw model inputs)
Used exclusively for offline URL parsing, deduplication, leakage-free domain-grouped splitting (`eTLD+1`), and feature extraction — never passed directly as categorical IDs into classifiers.

## 4. Raw URL Formatting & Collection Bias Audit

Measured directly on stripped raw `URL` strings (case-insensitive for scheme and `://www.` checks) to expose dataset formatting shortcuts before Step 2 feature engineering:

| Raw URL Pattern | Overall | `label = 1` (Legitimate) | `label = 0` (Phishing) | Legit − Phish (pp) |
| --- | ---: | ---: | ---: | ---: |
| Starts with `https://` | 184,046 (78.0534%) | **134,850 (100.0%)** | 49,196 (48.7354%) | **+51.2646** |
| Starts with `http://` | 51,749 (21.9466%) | **0 (0.0%)** | 51,749 (51.2646%) | **−51.2646** |
| Contains `://www.` | 176,611 (74.9002%) | **134,850 (100.0%)** | 41,761 (41.3701%) | **+58.6299** |
| Ends with `/` | 36,813 (15.6123%) | **0 (0.0%)** | 36,813 (36.4684%) | **−36.4684** |

> **Critical Step 2 Implications:**
> 1. Every legitimate URL in PhiUSIIL (`134,850 / 134,850`) begins with `https://www.` and none end with `/`. A naive lexical model trained on unnormalized strings could memorize collection formatting (`www.` presence, trailing `/`, `https://`) instead of genuine phishing indicators.
> 2. Notice that the CSV's precomputed `IsHTTPS` mean for `label=0` is `0.492238`, slightly higher than raw `starts_with_https` (`0.487354`). Step 2 feature extraction should compute URL-string features consistently from raw normalized strings.

## 5. Top Repeated Domains (`Domain` Column)

All 10 most frequent repeated values in the `Domain` column belong exclusively to `label = 0` (phishing), highlighting why **domain/eTLD+1-grouped splitting** is essential in Step 2:

| Domain | Total Rows | `label = 0` (Phishing) | `label = 1` (Legitimate) |
| --- | ---: | ---: | ---: |
| `ipfs.io` | 1,197 | 1,197 | 0 |
| `docs.google.com` | 526 | 526 | 0 |
| `mail.deliverylifesupport.com` | 370 | 370 | 0 |
| `cloudflare-ipfs.com` | 359 | 359 | 0 |
| `storageapi.fleek.co` | 318 | 318 | 0 |
| `gateway.pinata.cloud` | 275 | 275 | 0 |
| `gateway.ipfs.io` | 249 | 249 | 0 |
| `ipfs.litnet.work` | 223 | 223 | 0 |
| `cf-ipfs.com` | 190 | 190 | 0 |
| `s3.amazonaws.com` | 182 | 182 | 0 |

## 6. Complete Column Inventory (55 / 55 Categorized, 0 Uncategorized)

### A. Identifier & Raw String Columns (3)
| Column | Dtype | Notes |
| --- | --- | --- |
| `URL` | `str` | Raw URL string; used for offline lexical feature extraction & deduplication |
| `Domain` | `str` | Host/domain extracted by PhiUSIIL; used for duplicate/split auditing |
| `TLD` | `str` | Top-level domain string |

*(Note: `FILENAME` appears in standalone UCI ZIP downloads but is not included in the 55-column `ucimlrepo` ID 967 payload; always drop if present.)*

### B. Target Column (1)
| Column | Dtype | Notes |
| --- | --- | --- |
| `label` | `int64` | `1` = legitimate, `0` = phishing — **invert to `is_phishing = 1 - label`** |

### C. Leakage Proxy Column (1 — Excluded)
| Column | Dtype | Notes |
| --- | --- | --- |
| `URLSimilarityIndex` | `float64` | **EXCLUDED** — similarity against legitimate reference URL index (`== 100.0` gives 99.67% benchmark accuracy) |

### D. URL-String Lexical Columns (21 — Candidate Offline Signals)
| Column | Dtype | Status / Step 2 Review Note |
| --- | --- | --- |
| `URLLength` | `int64` | Offline URL-string length |
| `DomainLength` | `int64` | Offline domain length |
| `IsDomainIP` | `int64` | Whether host is an IP address |
| `TLDLength` | `int64` | Length of TLD |
| `NoOfSubDomain` | `int64` | Subdomain count |
| `HasObfuscation` | `int64` | Presence of obfuscated characters (e.g., percent-encoding) |
| `NoOfObfuscatedChar` | `int64` | Count of obfuscated characters |
| `ObfuscationRatio` | `float64` | Ratio of obfuscated chars to URL length |
| `NoOfLettersInURL` | `int64` | Alphabetic character count |
| `LetterRatioInURL` | `float64` | Alphabetic character ratio |
| `NoOfDegitsInURL` | `int64` | Digit count *(exact typo in PhiUSIIL schema)* |
| `DegitRatioInURL` | `float64` | Digit ratio *(exact typo in PhiUSIIL schema)* |
| `NoOfEqualsInURL` | `int64` | Count of `=` |
| `NoOfQMarkInURL` | `int64` | Count of `?` |
| `NoOfAmpersandInURL` | `int64` | Count of `&` |
| `NoOfOtherSpecialCharsInURL` | `int64` | Count of remaining special characters |
| `SpacialCharRatioInURL` | `float64` | Special character ratio *(exact typo in PhiUSIIL schema)* |
| `IsHTTPS` | `int64` | HTTPS flag *(recompute directly from URL string in Step 2; see Section 4 caveat)* |
| `CharContinuationRate` | `float64` | **Review in Step 2:** verify exact reproducibility purely from raw URL string |
| `TLDLegitimateProb` | `float64` | **Review in Step 2:** dataset-computed TLD probability — do NOT reuse raw CSV values at inference; exclude or fit strictly on training fold |
| `URLCharProb` | `float64` | **Review in Step 2:** dataset-computed character probability — do NOT leak global corpus frequencies across splits |

### E. Webpage / HTML / DOM-Only Columns (29 — Excluded)
All require fetching/parsing the live webpage and are excluded from offline URL-only detection:

| Column | Dtype | Column | Dtype |
| --- | --- | --- | --- |
| `LineOfCode` | `int64` | `HasSocialNet` | `int64` |
| `LargestLineLength` | `int64` | `HasSubmitButton` | `int64` |
| `HasTitle` | `int64` | `HasHiddenFields` | `int64` |
| `Title` | `str` | `HasPasswordField` | `int64` |
| `DomainTitleMatchScore` | `float64` | `Bank` | `int64` |
| `URLTitleMatchScore` | `float64` | `Pay` | `int64` |
| `HasFavicon` | `int64` | `Crypto` | `int64` |
| `Robots` | `int64` | `HasCopyrightInfo` | `int64` |
| `IsResponsive` | `int64` | `NoOfImage` | `int64` |
| `NoOfURLRedirect` | `int64` | `NoOfCSS` | `int64` |
| `NoOfSelfRedirect` | `int64` | `NoOfJS` | `int64` |
| `HasDescription` | `int64` | `NoOfSelfRef` | `int64` |
| `NoOfPopup` | `int64` | `NoOfEmptyRef` | `int64` |
| `NoOfiFrame` | `int64` | `NoOfExternalRef` | `int64` |
| `HasExternalFormSubmit` | `int64` | | |
