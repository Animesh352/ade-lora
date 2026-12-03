# Results and error analysis

| Run | Exact P | Exact R | Exact F1 (95% CI) | Lenient F1 | Detection F1 | Well-formed | Unseen-drug R |
|---|---|---|---|---|---|---|---|
| zero-shot | 0.002 | 0.005 | 0.003 (0.000 to 0.006) | 0.004 | 0.306 | 0.818 | 0.008 (n=128) |
| few-shot | 0.031 | 0.057 | 0.040 (0.028 to 0.052) | 0.057 | 0.340 | 0.612 | 0.062 (n=128) |
| qa-pipeline | 0.160 | 0.353 | 0.220 (0.199 to 0.244) | 0.303 | 0.426 | 1.000 | 0.320 (n=128) |
| lora | 0.520 | 0.618 | 0.565 (0.532 to 0.600) | 0.665 | 0.767 | 0.999 | 0.539 (n=128) |

## Error breakdown for `lora` on the test split

| Error type | Count |
|---|---|
| Negative sentences where the model reported a pair | 227 |
| Positive sentences where the model reported nothing | 14 |
| Gold pairs missed (exact) | 248 |
| Predicted pairs on negative sentences | 273 |
| Predicted pairs that overlap a gold pair but differ in span | 72 |
| Right drug, effect not in gold | 15 |
| Other wrong pairs | 10 |
| Predicted pairs with a span not copied from the sentence | 3 |

Exact recall by number of gold pairs in the sentence:

| Gold pairs per sentence | Recall | Gold pairs |
|---|---|---|
| 1 | 0.822 | 281 |
| 2 | 0.541 | 172 |
| 3+ | 0.393 | 196 |

## Examples (random, seed 0)

### Boundary mismatches

- Sentence: Abnormalities of the pupil and visual-evoked potential in quinine amblyopia.
  - Gold: [['quinine', 'Abnormalities of the pupil'], ['quinine', 'amblyopia']]
  - Predicted: [['quinine', 'Abnormalities of the pupil and visual-evoked potential']]
- Sentence: We report a case of baclofen withdrawal syndrome resulting from oral baclofen underdosing.
  - Gold: [['baclofen', 'withdrawal syndrome']]
  - Predicted: [['baclofen', 'baclofen withdrawal syndrome']]
- Sentence: Baclofen withdrawal syndrome resulting from underdosing of oral baclofen should be considered as a potential source of prolonged fever in the intensive care unit.
  - Gold: [['Baclofen', 'withdrawal syndrome'], ['baclofen', 'withdrawal syndrome']]
  - Predicted: [['baclofen', 'Baclofen withdrawal syndrome']]

### False alarms on negative sentences

- Sentence: Autoimmune hepatitis associated with the use of black cohosh: a case study.
  - Gold: none
  - Predicted: [['black cohosh', 'Autoimmune hepatitis']]
- Sentence: We report here the case of an immunocompetent 3(1/2)-year-old girl who developed encephalitis and herpes zoster opthalmicus 20 months after her immunization with varicella-zoster virus vaccine.
  - Gold: none
  - Predicted: [['varicella-zoster virus vaccine', 'encephalitis'], ['varicella-zoster virus vaccine', 'herpes zoster opthalmicus']]
- Sentence: Heparin is the most common cause; although the fall in platelet count tends to be modest, these cases are particularly dangerous because of associated thrombosis.
  - Gold: none
  - Predicted: [['Heparin', 'fall in platelet count']]

### Missed positive sentences

- Sentence: Cephalosporins are most likely associated with Vitamin K deficiency.
  - Gold: [['Cephalosporins', 'Vitamin K deficiency']]
  - Predicted: none
- Sentence: Disulfiram-like reactions with newer cephalosporins: cefmenoxime.
  - Gold: [['cefmenoxime', 'Disulfiram-like reactions']]
  - Predicted: none
- Sentence: The authors suggest that in patients with corneal ulcers refractory to conventional treatment who are receiving colchicine, cessation of colchicine therapy should be considered.
  - Gold: [['colchicine', 'corneal ulcers refractory to conventional treatment']]
  - Predicted: none

### Sentences whose drug never appears in training

- Sentence: Enalaprilat induced acute parotitis.
  - Gold: [['Enalaprilat', 'acute parotitis']]
  - Predicted: [['Enalaprilat', 'acute parotitis']]
- Sentence: Oral intake and acarbose were withheld and the ileus spontaneously resolved after 2 days.
  - Gold: [['acarbose', 'ileus']]
  - Predicted: none
- Sentence: Such a rapid and relentless progression of methyldopa-induced liver injury is undoubtedly rare, but it may be prevented by careful supervision of patients who exhibit liver function abnormalities early in the course of therapy.
  - Gold: [['methyldopa', 'liver injury']]
  - Predicted: [['methyldopa', 'liver injury']]
