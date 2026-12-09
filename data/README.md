Data is not committed. Recreate it with:

    python -m quakecd.data.hf_download

Layout after download:
  data/hf/                       original parquet files from huggingface.co/datasets/CSCRS/kate-cd
  data/raw/{train,val,test}/     NNNN_pre.png, NNNN_post.png (RGB), NNNN_mask.png (0 = intact, 255 = damaged)
  data/raw/manifest.csv          one row per pair (split, idx, size, damaged fraction, image hashes)
