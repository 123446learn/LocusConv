# Data and model provenance

## Hi-C studies

- RPE. [GEO GSE196034](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196034), [Nakato et al. (2023)](https://doi.org/10.1038/s41467-023-41316-4). The RPE experiment uses normal and NIPBL-depleted contacts. The example uses normal features on chromosome 22.
- H9. [GEO GSE288728](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288728), [Yu et al. (2026)](https://doi.org/10.1038/s42003-026-09838-x). The example uses normal features on chromosome 21. H9 supplies an independent study context for the RPE-trained models.
- The examples contain processed feature arrays, fitted scales, distance backgrounds, exported coefficients and reference predictions. The held-out treatment maps are not inputs to the example predictors. The training protocol uses treated responses in the training regions. Coordinates are hg38 at 25 kb.
- The original studies and [NCBI data policies](https://www.ncbi.nlm.nih.gov/home/about/policies/) cover the source records. This repository distributes derived examples and analysis tables. It does not mirror GEO files or include raw sequencing reads.

## Directed flight counts

Hadley Wickham's [nycflights13](https://doi.org/10.32614/CRAN.package.nycflights13) packages US Bureau of Transportation Statistics flight records. The analysis uses the [Python distribution by Michael Chow, version 0.0.3](https://pypi.org/project/nycflights13/0.0.3/) whose package metadata identifies CC0. The original [R package](https://cran.r-project.org/web/packages/nycflights13/index.html) also specifies CC0.

We count all 336,776 scheduled flight records, including 8,255 without a recorded departure. January fixes the 20 most frequent destinations, with alphabetical tie-breaking. The remaining destinations share one category. There are three origins. All twelve monthly matrices and the 39 zero cells are preserved. See [flight_inputs/provenance.json](flight_inputs/provenance.json) for the source URL, file digests and cutoff. To reconstruct the monthly inputs independently, download the referenced source archive from PyPI and run the following in a new directory.

```bash
python -B revision/flights_input.py nycflights13-0.0.3.tar.gz --out computed/months
```

## Model names

LocusConv is the local convolutional encoder, identified as Local32 in earlier study records. It has 25,160 parameters. Adding the contact and coarse-profile heads gives 54,282. Figure 2 illustrates the pairs + shares objective. The graph encoder comparison adapts the published architecture of [Zeng et al. (2025)](https://doi.org/10.1093/bib/bbaf183) to the shared decoder. See the [original Chrombus-XMBD project](https://github.com/bioinfoheroes/Chrombus-XMBD) for the original task and implementation.

| Internal identifier | Structural supervision plus |
| --- | --- |
| Off | No count term |
| Profiled | Pairs |
| BinShare | Bin shares |
| BlockTotal | Block total |
| BlockShape | Pairs and bin shares |
| PairTotal | Pairs and block total |
| Margins | Bin shares and block total |
| Poisson | All three count terms |
| Full or Mixed | Negative binomial counts |

The historical identifier `Pair` in the gradient controls refers to a projected negative binomial update. The `Profiled` identifier denotes the factorial pairs objective. The file `METHODS.csv` in the electronic tables maps the full set of historical names.

## Scope

The public demo ships the normal-input examples and parameters for nine RPE-trained fits. It checks predictions at both selected blocks across the two studies. The point estimates, intervals, transfer analysis and monthly forecasts can be rerun from the public files. The `legacy/` files retain historical model names and plotting identifiers. Scripts that use the entire processed study or every training checkpoint require additional data. `companions.json` records the digest of the full offline archive for provenance. This archive is separate from the demonstration.

The source data, software packages and linked third-party projects retain their own terms. No license to third-party material is granted here.
