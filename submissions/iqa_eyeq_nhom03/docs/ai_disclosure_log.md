# AI disclosure log — Group N03 (ET4248, topic 2.7 iqa_fundus)

**Tool:** Claude (Anthropic), used through claude.ai.
**Policy:**
- No patient data, personal information or API keys were given to the tool.
- Every number in the report comes from the team's own notebook runs, and the files in `src/03_Code/` record those numbers.
- The team reviewed, ran and edited all AI-assisted code and text, and takes full responsibility for the content.

| Work item | Purpose | Main prompts (summarised) | What the team checked |
|---|---|---|---|
| Literature matrix | Summarise and translate the team's review sheet | "Recreate our literature-review sheet in English"; "summarise these fundus-IQA papers into a comparison table" | DOIs checked against Crossref; papers read by the team |
| Improvement plan, E5a/E5b notebooks | Plan and scaffold code | "From the baseline results, what is the improvement plan?"; "build notebooks for an asymmetric Reject threshold and a focal-loss variant" | Run on Colab by the team; τ rule re-done on validation by the team |
| Report and slides | Drafting and editing | "Draft an IEEE-style paper from our result files"; "translate and trim the slide deck; move it to the HUST template; add the script to speaker notes" | Every number compared against the result files; wording edited by the team |
| E6 (after reviewer feedback) | Scaffold code | "Build a notebook testing several colour spaces, a high-pass branch and cross-attention, with the same split and gate" | Run on Colab (A100) by the team; RGB-only control R0 added after reviewing the first results |
| E7, datasheet, TRIPOD+AI, repository | Scaffold code and documents | "Build a logistic-regression baseline on hand-crafted quality features through the same gate"; "write a datasheet"; "fill the TRIPOD+AI checklist against our report" | E7 run on Colab by the team; checklist items checked against report sections |

**Corrections made during review:**
- Earlier drafts chose the Reject threshold τ from a test-set sweep. This was replaced with τ = 0.37, chosen on the validation set (rule fixed before testing).
- The E6 conclusions were revised after the backbone-matched control R0 showed that most of the gain came from the backbone.
