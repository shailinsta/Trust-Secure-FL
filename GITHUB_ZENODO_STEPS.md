# GitHub + Zenodo steps for ZT-TrustFed (adapted from the supplied TASDF instructions)

1. GitHub → New repository, name `ZT-TrustFed` (the manuscript already cites github.com/HiddenLogicX/ZT-TrustFed), Public. Do not add README/licence in the web form (they are in this folder; add a licence later if the authors choose one).
2. Add file → Upload files: upload the **contents** of this folder (keep `code/ figures/ tables/ results/ logs/`, `README.md`, `requirements.txt`, `CITATION.cff`, `.zenodo.json`). Commit message: `Initial TrustSec-FL project release`.
3. Check: no passwords/tokens/private links; the logs contain the path `/home/researcher2/...` — delete those lines or accept them.
4. Releases → Create a new release → tag `v1.0.0`, title `TrustSec-FL v1.0.0`, then Publish.
5. zenodo.org → log in with GitHub → Settings → GitHub → switch ON `ZT-TrustFed` (do this BEFORE publishing the release, otherwise re-publish it). Zenodo reads `.zenodo.json` for title, authors, keywords and version; review them on the record page and publish.
6. Copy the real DOI (`10.5281/zenodo.…`) and record URL. Put the DOI badge in README (section "DOI"), in `CITATION.cff`, and in the manuscript's Data and Code Availability statement. Never guess or hand-type a DOI.
