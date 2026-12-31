# Development only · 12 items

Before the final ten-task experiment, the reduced 300M model scored the first 12 blocks of the 120-block prototype on CPU. The threshold of 8/12 on each plain anchor served only to diagnose prompt difficulty. Only counting cleared both. These observations informed the revision and are excluded from the final evaluation. The remaining 108 prototype blocks were never used for a final test.

[Scores](development.npy) have axes item, task, form, candidate and metric in the order in [design.py](design.py). The five forms are plain whole, plain suffix, semicolon, spaced and joined. The four candidates are derived from the whole, suffix, wrong prefix and wrong suffix. Both total and token-normalized log probabilities are saved. The [development table](screen.csv) shows strict wins. An earlier ascending-only insertion pilot gave 2/12 whole and 6/12 suffix wins. After changing order direction and rank offsets these became 5/12 and 5/12. Only the revised pilot has retained raw arrays.

The [local check](local_check.py) expects the exact local checkpoint. Run in a separate copy because the script writes development.npy. Do not pool this pilot with the 24 plain development items or the [240 evaluation items](../ten/) in the final design.
