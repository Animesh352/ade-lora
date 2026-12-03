# Results and error analysis

| Run | Exact P | Exact R | Exact F1 (95% CI) | Lenient F1 | Detection F1 | Well-formed | Unseen-drug R |
|---|---|---|---|---|---|---|---|
| zero_shot | 0.002 | 0.005 | 0.003 (0.000 to 0.006) | 0.004 | 0.306 | 0.818 | 0.008 (n=128) |
| few_shot | 0.031 | 0.057 | 0.040 (0.028 to 0.052) | 0.057 | 0.340 | 0.612 | 0.062 (n=128) |
| qa_pipeline | 0.160 | 0.353 | 0.220 (0.199 to 0.244) | 0.303 | 0.426 | 1.000 | 0.320 (n=128) |
| lora_1to1 | 0.520 | 0.618 | 0.565 (0.532 to 0.600) | 0.665 | 0.767 | 0.999 | 0.539 (n=128) |
| lora | 0.729 | 0.604 | 0.660 (0.626 to 0.697) | 0.748 | 0.867 | 1.000 | 0.516 (n=128) |

## Error breakdown for `lora` on the test split

| Error type | Count |
|---|---|
| Negative sentences where the model reported a pair | 65 |
| Positive sentences where the model reported nothing | 47 |
| Gold pairs missed (exact) | 257 |
| Predicted pairs on negative sentences | 71 |
| Predicted pairs that overlap a gold pair but differ in span | 54 |
| Right drug, effect not in gold | 14 |
| Other wrong pairs | 7 |
| Predicted pairs with a span not copied from the sentence | 3 |

Exact recall by number of gold pairs in the sentence:

| Gold pairs per sentence | Recall | Gold pairs |
|---|---|---|
| 1 | 0.769 | 281 |
| 2 | 0.558 | 172 |
| 3+ | 0.408 | 196 |

## Examples (random, seed 0)

### Boundary mismatches

- Sentence: The authors report a case of acute pancreatitis (AP) occurring in a patient under treatment with carbamazepine (CBZ) for post-traumatic petit mal epilepsy, and review the current literature of drug-induced AP.
  - Gold: [['carbamazepine', 'pancreatitis'], ['CBZ', 'pancreatitis']]
  - Predicted: [['carbamazepine', 'acute pancreatitis'], ['CBZ', 'acute pancreatitis']]
- Sentence: We report on three patients who developed acute liver damage during therapy with itraconazole, and in whom liver biopsy specimens were obtained.
  - Gold: [['itraconazole', 'liver damage']]
  - Predicted: [['itraconazole', 'acute liver damage']]
- Sentence: CONCLUSION: The findings in these two patients suggest that colchicine may delay corneal wound healing.
  - Gold: [['colchicine', 'delay corneal wound healing']]
  - Predicted: [['colchicine', 'corneal wound healing']]

### False alarms on negative sentences

- Sentence: A 55-year-old woman who had been receiving treatment with amiodarone for recurrent supraventricular tachyarrhythmias became thyrotoxic after 30 months of treatment.
  - Gold: none
  - Predicted: [['amiodarone', 'thyrotoxic']]
- Sentence: An exaggerated hypertensive response to glycopyrrolate therapy for bradycardia associated with high-dose dexmedetomidine.
  - Gold: none
  - Predicted: [['glycopyrrolate', 'exaggerated hypertensive response']]
- Sentence: CONCLUSIONS: Ovulation induction therapy with clomiphene citrate may precipitate uveitis.
  - Gold: none
  - Predicted: [['clomiphene citrate', 'uveitis']]

### Missed positive sentences

- Sentence: Recombinant human interferon-alpha has been used in the treatment of several cancers, but there have been several reports that it may exacerbate psoriasis or trigger off its onset.
  - Gold: [['Recombinant human interferon-alpha', 'exacerbate psoriasis or trigger off its onset']]
  - Predicted: none
- Sentence: These novel findings may offer specific therapeutic targets in the treatment of BCNU-associated pulmonary fibrosis.
  - Gold: [['BCNU', 'pulmonary fibrosis']]
  - Predicted: none
- Sentence: In the third child, the tics ceased after CBZ discontinuation.
  - Gold: [['CBZ', 'tics']]
  - Predicted: none

### Sentences whose drug never appears in training

- Sentence: Such a rapid and relentless progression of methyldopa-induced liver injury is undoubtedly rare, but it may be prevented by careful supervision of patients who exhibit liver function abnormalities early in the course of therapy.
  - Gold: [['methyldopa', 'liver injury']]
  - Predicted: [['methyldopa', 'liver injury']]
- Sentence: The rash seen in this patient, who was treated with cephalexin, may be similar to the rash seen with ampicillin treatment of patients with infectious mononucleosis.
  - Gold: [['cephalexin', 'rash'], ['ampicillin', 'rash']]
  - Predicted: [['cephalexin', 'rash']]
- Sentence: PURPOSE: To report a case of traumatic flap dehiscence and Enterobacter keratitis 34 months after LASIK.
  - Gold: [['LASIK', 'Enterobacter keratitis'], ['LASIK', 'traumatic flap dehiscence']]
  - Predicted: none
