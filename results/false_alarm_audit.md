# Hand audit of LoRA false alarms (first run, 1:1 negatives)

The first LoRA run (results/lora_1to1) reported a pair on 227 test sentences that the corpus marks as negative.
I read a random sample of 40 of them (seed 1) and judged each one myself. These are my own calls, not expert annotation.

- Reads as an ADE report that the corpus left unannotated: 13
- Arguable (hedged, implied, or the effect span is vague): 7
- Model error (no drug caused the condition, or the condition was being treated): 20

So a real share of the false alarms are likely missing labels in the corpus, which means exact precision is understated by an unknown amount. The rest are genuine mistakes, mostly the model reading a treated condition or a disease cause as an adverse effect.

| # | Sentence | Predicted | My call |
|---|---|---|---|
| 0 | Aortic thrombosis resolved with enoxaparin in a patient treated with cisplatin-based regimen for small cell lung cancer. | cisplatin / Aortic thrombosis | arguable |
| 1 | The profound hyperkalemia that occurred in these two patients is thought to be the result of an inability to metabolize the administered arginine and excrete the excess extracellular potassium. | arginine / hyperkalemia | reads as an ADE report |
| 2 | An unusual case of chronic coronary artery dissection: did cisplatin play a role? | cisplatin / chronic coronary artery dissection | arguable |
| 3 | Although hypophosphatemia induced by aluminum-containing antacids is rare, treatment of peptic ulcer disease with a combination of two aluminum-containing agents may increase the risk of clinically significant hypophosphatemia. | aluminum / hypophosphatemia | reads as an ADE report |
| 4 | Thrombosis, leiomyoma and GnRH-a therapy. | GnRH-a / Thrombosis; GnRH-a / leiomyoma | model error |
| 5 | Adverse effect of verapamil in myasthenia gravis. | verapamil / myasthenia gravis | arguable |
| 6 | 16 patients with cutaneous or subcutaneous melanoma recurrence on an extremity were treated with regional perfusion with Melphalan. | Melphalan / subcutaneous melanoma recurrence | model error |
| 7 | The patient was then dialyzed for presumed acyclovir toxicity. | acyclovir / toxicity | reads as an ADE report |
| 8 | Methyldopa was discontinued, but after exhibiting transient clinical improvement, the patient's condition progressively deteriorated until she died of hepatic failure, in spite of therapy with massive doses of corticosteroids and other nonspecific measures. | Methyldopa / hepatic failure | reads as an ADE report |
| 9 | The first case of keratitis caused by Nocardia exalbida. | Nocardia exalbida / keratitis | model error |
| 10 | We describe two patients with rheumatoid arthritis who developed chronic inflammatory demyelinating polyneuropathy (CIDP) during their course of therapy with TNF-alpha antagonists. | TNF-alpha antagonists / chronic inflammatory demyelinating polyneuropathy; TNF-alpha antagonists / CIDP | reads as an ADE report |
| 11 | Because of the presence of severe ascites and massive ovarian enlargement, it was elected to treat this patient with methotrexate therapy rather than surgery. | methotrexate / massive ovarian enlargement | model error |
| 12 | After development of the tics in 2, CBZ was continued at the same or higher dose, and the tics abated and then ceased spontaneously < or = 6 months. | CBZ / tics | reads as an ADE report |
| 13 | METHODS: A single patient who developed uveitis while taking clomiphene citrate is described. | clomiphene citrate / uveitis | reads as an ADE report |
| 14 | He had a 1-year history of mechanical aortic valve replacement and coronary stent placement because of myocardial infarction and he was taking warfarin and clopidogrel. | warfarin / myocardial infarction; clopidogrel / mechanical aortic valve replacement; warfarin / mechanical aortic valve replacement; clopidogrel / coronary stent placement | model error |
| 15 | Corticosteroid therapy is a rare but possible independent predisposition to PCP. | PCP / PCP | model error |
| 16 | A 55-year-old woman who had been receiving treatment with amiodarone for recurrent supraventricular tachyarrhythmias became thyrotoxic after 30 months of treatment. | amiodarone / thyrotoxic | reads as an ADE report |
| 17 | Finally, leukocyte and platelet counts increased and remained within normal range following IgG therapy in the third patient having SLE-associated leuko- and thrombocytopenia. | IgG / leuko- and thrombocytopenia | model error |
| 18 | We report here three patients with hematologic malignancies and one patient with metastatic carcinoma with chemotherapy-induced leukoencephalopathy. | chemotherapy / leukoencephalopathy | reads as an ADE report |
| 19 | Atypical antipsychotic induced mild hypothermia. | Atypical antipsychotic / mild hypothermia | reads as an ADE report |
| 20 | The 5 neonates with antral hyperplasia had received prostaglandin E1 for longer periods (mean [+/- SD] duration, 569 +/- 341 hours) than the 65 normal neonates (54 +/- 58 hours, P less than 0.001) or the 4 neonates with clinical signs of gastric obstruction (119 +/- 60 hours, P less than 0.05). | prostaglandin E1 / gastric obstruction | arguable |
| 21 | The neuropathological changes had features similar to those seen in leukoencephalopathy with intrathecal administration of methotrexate. | methotrexate / neuropathological changes | model error |
| 22 | Discontinuation of etanercept led to control of heart function. | etanercept / control of heart function | model error |
| 23 | Rapid warfarin reversal with factor VIIa in an elderly trauma patient with retroperitoneal hematoma. | warfarin / retroperitoneal hematoma | model error |
| 24 | In 1993, a case of PI with nephrotic syndrome following steroid treatment was reported in Japan. | steroid / PI with nephrotic syndrome | arguable |
| 25 | We report here the case of a patient with peritoneal metastases of GIST involving the pelvis treated by imatinib. | imatinib / peritoneal metastases of GIST | model error |
| 26 | CONCLUSIONS: RPE tear is a complication that may occur following PDT in particular when the PDT is applied to an occult subfoveal CNV. | PDT / RPE tear | model error |
| 27 | The potential role of serotonin in the development of this serious complication is discussed. | serotonin / serious complication | model error |
| 28 | A case is presented in which the catatonic-like behavior and extrapyramidal sequelae of the neuroleptic malignant syndrome responded to combined treatment with anticholinergics and levodopa/carbidopa. | levodopa / catatonic-like behavior; carbidopa / extrapyramidal sequelae | model error |
| 29 | CONCLUSION: This is the first report of keratitis caused by Nocardia exalbida. | Nocardia exalbida / keratitis | model error |
| 30 | METHODS: This is a case of angiosarcoma developing 5 years after curative therapy for T3N0 squamous cell carcinoma of the supraglottic larynx. | T3N0 / angiosarcoma | model error |
| 31 | In this paper we present a patient with the diagnosis of nephrotic syndrome and a known history of hepatitis C who received IFNalpha therapy for newly diagnosed CML. | IFNalpha / hepatitis C | model error |
| 32 | Adult respiratory distress syndrome as a severe immune reconstitution disease following the commencement of highly active antiretroviral therapy. | antiretroviral / Adult respiratory distress syndrome | reads as an ADE report |
| 33 | We report a case of autoimmune hepatitis likely triggered by the use of black cohosh (Actaea racemosa), an agent marketed to treat menopause symptoms. | black cohosh / autoimmune hepatitis | reads as an ADE report |
| 34 | Serum sickness consists of a systemic reaction resulting from the formation of soluble circulating immunocomplexes after the introduction of a foreign substance into the body We studied a 38-year-old woman diagnosed with anxiety, depression and right sacroileitis who was treated with phenylbutazone, ranitidine, clomipramine and levomepromazine. | ranitidine / Serum sickness; clomipramine / Serum sickness | model error |
| 35 | A case of nephrotic syndrome treated with associated cyclophosphamide and corticosteroids came to our attention after over 2 years of self-administered immunosuppressive therapy which remained unchanged and uncontrolled during this period. | cyclophosphamide / nephrotic syndrome; corticosteroids / nephrotic syndrome | model error |
| 36 | There is no case of acute bilateral parotitis reported previously with i.v. enalaprilat. | enalaprilat / acute bilateral parotitis | reads as an ADE report |
| 37 | Transient high rates of infusion of Intralipid appears to be a factor in the aetiology of the condition. | Intralipid / aetiology | arguable |
| 38 | Despite aggressive therapy with amphotericin B, the neonate succumbed to overwhelming systemic candidiasis. | amphotericin B / overwhelming systemic candidiasis | model error |
| 39 | She presented the same symptoms after oral intake of metamizole. | metamizole / symptoms | arguable |

## Retrained model (all negatives)

The retrained model (results/lora) still reports a pair on 10 of these 40 sentences: 5 of the 13 that read as ADE reports, 1 of the 7 arguable ones and 4 of the 20 model errors. All 65 of its false alarms on the test split are among the first run's 227.
