# ResearchRubrics

This integration follows Sharma et al., *ResearchRubrics* (arXiv:2511.07685).
Each response is judged separately against every weighted criterion. The judge
must return `Satisfied`, `Partially Satisfied`, or `Not Satisfied`; these map to
1, 0.5, and 0. The task score is the weighted sum divided by the sum of positive
weights, including negative-weight penalties in the numerator. The dataset is
the official `ScaleAI/researchrubrics` `processed_data.jsonl` file.
