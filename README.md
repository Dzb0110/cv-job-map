# Map yourself: which jobs fit my CV?

Turns my CV and 10 job descriptions into **embeddings** (lists of numbers that capture meaning), ranks the jobs by **cosine similarity** to my CV, and draws everything as dots with **PCA**.

## Run
```bash
pip install sentence-transformers scikit-learn matplotlib
python map_me.py            # real embeddings (all-MiniLM-L6-v2, downloads ~90 MB once)
python map_me.py --simple   # no download: word-count method, for comparison
```
Output: a ranked list in the terminal and `map.png`.

## What happens
1. Read `cv.txt` and every file in `jobs/`
2. Embed each text into 384 numbers
3. Cosine similarity between my CV and each job (1 = same meaning)
4. PCA squeezes 384 numbers into 2, so each text becomes a dot
5. Purple dots = top 3 matches

## What I learned
- Embeddings match **meaning**; the `--simple` method only matches **words**. Compare the two rankings.
- PCA keeps the biggest differences but loses detail, so the cosine numbers are more exact than distances on the picture.

Swap the sample job descriptions in `jobs/` for real ones from my job tracker to see where I really fit.
