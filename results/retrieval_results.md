# Retrieval results

50 in-corpus queries (gold chunks hand-labelled) and 12 out-of-corpus queries. Corpus: RBI BE(A)WARE booklet + press release, 82 chunks. 95% CI: bootstrap over queries.

## Overall

| Method | Recall@5 | Hit@5 | MRR | ms/query |
|---|---|---|---|---|
| bm25 | 0.853 (0.770 to 0.930) | 0.940 (0.860 to 1.000) | 0.861 (0.776 to 0.937) | 0.4 |
| dense | 0.807 (0.723 to 0.883) | 0.940 (0.860 to 1.000) | 0.823 (0.734 to 0.905) | 11.2 |
| hybrid | 0.847 (0.760 to 0.920) | 0.940 (0.860 to 1.000) | 0.878 (0.799 to 0.950) | 11.8 |

## By query type

| Query type | n | Method | Recall@5 | Hit@5 | MRR |
|---|---|---|---|---|---|
| keyword | 16 | bm25 | 1.000 | 1.000 | 1.000 |
| keyword | 16 | dense | 0.969 | 1.000 | 0.969 |
| keyword | 16 | hybrid | 1.000 | 1.000 | 0.969 |
| message | 14 | bm25 | 0.833 | 1.000 | 0.780 |
| message | 14 | dense | 0.583 | 0.857 | 0.646 |
| message | 14 | hybrid | 0.762 | 0.929 | 0.808 |
| situation | 20 | bm25 | 0.750 | 0.850 | 0.807 |
| situation | 20 | dense | 0.833 | 0.950 | 0.831 |
| situation | 20 | hybrid | 0.783 | 0.900 | 0.854 |

## Can the top score tell whether guidance exists?

- AUROC of top-1 embedding cosine: **1.000** (mean 0.549 in-corpus vs 0.201 out-of-corpus)
- AUROC of top-1 BM25 score: **0.958**
- Only the 5 scam-adjacent out-of-corpus queries (refund, electricity, customs, challan): embedding AUROC **1.000**, BM25 AUROC **0.960**
- Highest out-of-corpus top-1 cosine 0.287 vs lowest in-corpus 0.341

## Hybrid misses at 5

- `Q007` (situation): Is it safe to plug my phone into the charger at the airport  
  gold: A11/modus-operandi, A11/precautions; got: C/for-safe-internet-browsing, C/factors-indicating-that-a-phone-is-being-spied, C/for-safe-internet-banking, A10/precautions, C/for-device-computer-security
- `Q017` (situation): I think I have been cheated online, what should I do first  
  gold: C/actions-to-be-taken-after-occurrence-of-a-fraud, C/file-a-complaint; got: A13/precautions, A3/precautions, A7/precautions, C/general-precautions, A10/precautions
- `Q044` (message): Your SIM will be blocked in 24 hours. Call 9123456789 and share the OTP to continue service  
  gold: A2/modus-operandi, A2/precautions; got: A7/modus-operandi, A7/precautions, C/actions-to-be-taken-after-occurrence-of-a-fraud, G/vishing, B3/modus-operandi
