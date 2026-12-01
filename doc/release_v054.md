# v0.5.4 release report

Dataset built with `config_v054.json` (mirrored by `config.json`) on the
reference corpus of 2,276 files; 1,958 PDFs went to the text pipeline and
311 IFC models to the VLM pipeline. This note records what changed, what the
run produced, and the checks the output passed.

## Text track

### Corpus routing cascade

`--doc-routing auto` no longer relies on filename signals alone. Routing now
runs as a cascade declared in config (`corpus_routes` conditions, evaluated in
order):

1. **Glob** — path patterns settle the obvious folders first (no model call).
2. **Structural gate** — documents that are forms or blank templates
   (almost no body text per page) are dropped before any model sees them;
   105 blank-form documents left the run this way.
3. **Embedding classifier** (`routing_classifier`) — nearest-centroid
   labelling over an Ollama embedding model (default `nomic-embed-text`).
   Labels and their example sentences live in config, so swapping corpus or
   language means editing text, not code. The `search_document:` prefix the
   embedder was trained with is applied automatically.
4. **LLM cascade** — only documents still unlabelled after the cheap stages
   reach the generative model.

The signal-weight scoring described in the README remains the fallback when no
`corpus_routes` are configured.

### Refusal twins

Refusal training rows teach the model to decline when the passage lacks the
evidence — but a refusal corpus with no matching answerable examples teaches
blanket refusal instead. `refusal_twin_ratio` (0.3 in this release) pairs a
fraction of answerable samples with a *twin* built from the same chunk whose
question asks for a value the passage does not contain. Twin invariants,
enforced at build time and re-checked by the gate script:

- the refusal answer carries **no measured value** (a document title like
  "…변경(2회)…" would leak a numeral into the refusal text; such twins are
  discarded rather than written);
- `evidence` is empty;
- no numeric value is shared between the twin's context and its answer.

`star_task_share_cap` caps refusal rows at 8% of STaR output so the refusal
behaviour is represented without dominating the mix. The run came in at 2.0%.

### Holdout separation

`holdout_file` points at the kcbench holdout manifest
(`ground_truth_*/holdout.json`). Documents named there are withheld from every
training writer — 811 documents in this run — and matching is keyed by
`<category>/<stem>`, not bare filename, so two documents with the same name in
different folders cannot shadow each other.

### Gate

`scripts/check_v054_pilot.py` passes a run only when all three hold:

| check | threshold | this run |
|---|---|---|
| refusal share of STaR rows | ≤ 8% | 2.0% |
| twin invariant violations | 0 | 0 (302 twins) |
| holdout leaks into training files | 0 | 0 |

### Output

![text rows per track](v054_text_tracks.png)

| file | rows |
|---|---|
| `sllm_training_data.jsonl` (SFT) | 13,955 |
| `star_training_data.jsonl` | 13,925 |
| `rlvr_training_data.jsonl` | 13,955 |
| `dapt_training_data.jsonl` | 13,374 |
| `dpo_training_data.jsonl` | 11,324 |
| `rag_corpus.jsonl` | 19,090 |
| rejected (verifier) | 3,202 |

STaR kept 13,925 of 13,955 candidate rows (99.8%). 76 chunks failed their LLM
call and were skipped; both figures are in line with earlier releases.

Every supervised row now carries top-level provenance — `doc_id`,
`chunk_index`, `source_date`, `version`, `license` — and a stable id of the
form `<doc_key>#<n>`, numbered per document so a partial regeneration does not
renumber the rest of the dataset. Consumers (splitting, dedup, licence audits)
previously had to parse `source_doc_ids` heuristically for the same facts.

## VLM track

Four defects in the image track were fixed together; all are visible in the
per-sample metadata, so the fixes can be audited row by row.

- **Per-render visibility record.** The z-buffer rasteriser now keeps the
  triangle→element index, so every render records which elements are actually
  visible in it and at how many pixels. Samples are grounded on what their
  render shows (top elements by pixel count, capped at 10), not on the first
  elements of the group. `metadata.bim_element_ids` therefore differs between
  renders of the same group.
- **Camera in metadata.** Each sample records the `elev`/`azim`/projection of
  the render it was built from, and a per-model `render_catalog.json` lists
  every render with its camera and visible elements.
- **No render-copy fallback by default.** When ComfyUI is unreachable the
  pipeline previously copied the BIM render in place of the site photo,
  silently pairing a "photo" question with a rendering. That now requires
  opting in (`vlm_allow_render_copy_fallback`, default `false`); otherwise the
  sample is skipped.
- **Constructed hard negatives.** `vlm_hard_negative_ratio` (0.3) adds
  absence questions built without any model call: the target is an element
  type present in the model but **not visible in this render**, the label is
  `absent`, the evidence list is empty. Selection spreads evenly over renders.
  The same construction-over-generation philosophy as the text track's
  refusal twins.

### Output

![vlm samples per task](v054_vlm_tasks.png)

7,785 samples from 172 of the 311 IFC models — the other 139 are geometry-free
test fixtures or fall under `ifc_min_elements_per_group` and are skipped by
rule. 1,089 perspective renders × 7 tasks, plus 162 hard negatives. Camera
metadata is present on all 7,785 rows; all 172 models wrote their
`render_catalog.json`.

Known limits, left in the data deliberately:

- 246 rows (3.2%) carry the empty fallback output (`answer: ""`,
  `label: "unknown"`) written when the vision model times out; the pipeline
  records the miss honestly instead of inventing an answer. Filter on empty
  `answer` before training if unknowns are unwanted.
- Hard negatives are 2.1% of rows, below the nominal 30% of renders, because
  a negative needs an element type that exists in the model yet is absent
  from the render — small single-type test models offer no such candidate.
  The ratio applies where a candidate exists.

## Reproducing

```bash
# text track (holdout manifest path set in config_v054.json)
python main.py -c config_v054.json --dataset all --doc-routing auto

# gate
python scripts/check_v054_pilot.py <output-dir>

# VLM track
python main.py -c config_v054.json --ifc <model.ifc> ...
```
