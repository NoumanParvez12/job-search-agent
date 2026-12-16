# Calibration rubric
Label each (query, job) pair 1 or 0 from what is shown: title, location, work type, experience level and the first 800 characters. For every row, ask in order and stop at the first "no":
1. Is the title the same kind of job as the query?
2. Is every constraint in the query (remote, contract, state, experience level) shown as satisfied?
If both are yes, the label is 1. Otherwise 0.
- Constraint contradicted or not shown at all: 0.
- The location, work type and experience level columns count as shown, even though they are sometimes wrong. Write "conflict" in the note column when the text contradicts a column.
- Write "borderline" in the note column for judgment calls.
Labeled by me, one labeler, before running the judge.