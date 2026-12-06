# How the Pythia experiments were designed

## Copying a word in the requested case

Given four repetitions of a word, the target was to predict the same word with an initial capital in `display` mode and entirely in lowercase in `storage` mode. Separate word lists and sentence frames were reserved for fitting the edit, selecting a configuration on validation, and testing that selection. Ordinary unfinished sentences supplied a control for changes outside the task. [Original design, prompts and word lists](prototype/design.json)

For each fit frame and mode, the researchers subtracted the residual vector at the final token of a lowercase sequence from that of the corresponding capitalized sequence. They averaged those differences to obtain a direction. An affine gate was fitted by ridge regression to the unmodified MLP inputs at the final token, with label 1 for display and 0 for storage. The relative ridge coefficient was 0.05 and the random seed was 48931.

- **B** added the direction globally at the middle block (`number_of_blocks // 2`) at strength 1. This was the fixed baseline inspired by contrastive activation addition.
- **C** used the same global addition and selected the block and strength on validation.
- **D** used the same direction with an activation-dependent coefficient from the MLP gate. Its search covered the same blocks and strengths as C. A control for D replaced the output direction with a random direction of equal norm.

For C and D the grid contained a shared zero-strength case and four nonzero strengths per block (0.25, 0.5, 1 and 2). The validation utility combined three terms. First, average the conditional probability of the correct case in each mode, restricting the choice to the two case variants. Second, add half the mean top-1 accuracy for copying the word in either case across the two modes. Third, subtract the mean KL divergence on ordinary continuations, in nats. Ties went to the lower strength and then the earlier block. Each method retained a single configuration before evaluating the test set. The scores and counts for individual metrics were also recorded.

## Triggering the intervention from the prefix

After the MLP gate produced a null result, a follow-up tested whether the prefix identifies the requested mode early enough to restrict the intervention to the prediction being scored. The design was declared before the new evaluation. The fresh word list excluded overlap before scoring. Four new frames, ordinary sentence completions and eight off-task sentences containing marker words tested transfer and false triggers. [Original follow-up design and examples](prototype/followup_design.json)

| Arm | Intervention at the last token |
|---|---|
| A | No intervention. |
| B | Add the direction globally at the middle block with strength 1. |
| C | Use the same injection and select the block and strength on the original validation set. |
| D | Apply the edit only if the largest cosine similarity between any prefix token embedding and a display-marker embedding observed in fitting exceeds 0.85. The threshold was fixed in advance. |
| X | Apply the edit when an external binary rule finds the literal word `display`. This lexical comparison used the same grid. |
| R | Use D's layer, strength and trigger, replacing its edit direction with a random vector of equal norm. |

The follow-up reused the original fit and validation splits, utility function and grid. The eight off-task sentences were scored independently for KL divergence and false triggers. A paired bootstrap compared D with C on the independent words, holding sentence frames fixed, with 10,000 resamples. The prompts reuse the same two mode markers, which limits conclusions about generalization to new markers.

## Choosing a layer by causal patching

Could ranking sites on fit pairs predict which of six nonzero bias edits would perform best on validation? Each pair used the same word, frame and mode. The donor prefix repeated the capitalized word four times. The recipient repeated its lowercase version. Both were aligned at their final non-padding token. The two candidate sites in each block were its residual output and the output of the MLP projection `dense_4h_to_h`. [Original causal design](causal/design.json)

The margin was the logit of the capitalized word minus that of the same word in lowercase. The recovery score was the sum of the patched-minus-lowercase margins divided by the sum of the capitalized-minus-lowercase margins. Sites were ranked from high to low with no clipping. Two controls used the identical lowercase donor and a capitalized donor carrying the next word in fit order, within the same frame and mode. Top-1 accuracy for the intended capitalized word was recorded separately.

Both site rankings were compared with the existing validation scores for the six all-position bias edits at strength 1. Validation utility was the primary ranking and display accuracy the secondary ranking. Block 3 (the middle) and the last block supplied simple baselines. The comparison was repeated on the prior follow-up's final-token edits. The analysis used the fit and validation data. Bootstrap samples kept the frames and modes for each word together, with seed 9427. There were six sites of each kind, so a rank correlation is descriptive here.

## Composing two edits and restoring the base

The second rule required the next token to be ` yes` after the terminal marker `cobalt` and ` no` after `saffron`. Fitting held out all test names and frames. The edit moved the two output rows in opposite directions. The comparison covered each edit alone, both application orders, a refit after the bias edit and restoration of the base. The evaluator checked every output logit and model parameter when restoring the original weights. [Composition protocol and exact English prompts](composition/protocol.json) · [Results across all four experiments](README.md)
