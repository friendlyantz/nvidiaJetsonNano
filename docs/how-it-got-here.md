# How it got here: from hand-written rules to a GPU search

**The problem.** A camera overlooks a kitesurfing spot. The goal is a public page that shows who's out: a box on every kite and a short clip of each one. The hardware is a Jetson Nano, a small board with a weak CPU and a small GPU. And on this camera's fisheye lens a kite is about **6×9 pixels**, far too small for off-the-shelf object detectors, which want 20 pixels or more. This is the six-day path from there to a model searching the whole picture on the GPU. Every step was checked by **replaying** recorded video through the detector and counting what it would have done.

## Day 1: rules, because there was nothing to learn from

With no labelled examples, the first detector was hand-written: look for small dots darker or more colourful than their surroundings, inside a hand-drawn water area, that weren't there 15 seconds ago, seen twice in a row. On a 4-minute recording with kites out, **all 17 things it tracked were kites**. A labelling page went up the same day: every dot the rules found is saved as a small crop, to tap kite or not.

## Days 2–3: a small neural network as a second opinion

Then light wind brought a sailing school, and the rules fell apart: sail edges, hulls and masts made **1,263 tracks on a boat day, against 77 on a kite day**. The fix was a small neural network (a CNN) that looks at a 64×64-pixel crop around each dot and says kite or not, in ~4 ms on the Jetson's CPU. Trained on the 467 kites labelled by then, it took a boat recording from **8 false public clips to 0**. The labelling page started showing the crops the CNN is least sure about first, so every label teaches it the most.

## Days 3–4: loosen the rules, let the network catch the mistakes

With the CNN filtering, the rules could be made more sensitive step by step: kites boxed on a test recording went from **45% to 61%** of the time. Kites the rules still missed could be clicked in by hand (374 so far).

But the rules set a ceiling: the CNN can only judge what the rules offer it. White kites against the far shore's buildings never stand out, and the rules found **0 of 24**. A "what changed" finder caught 19 of them, but live it also boxed the skyline every minute or two and was pulled after 26 minutes.

## Days 4–5: record everything, learn from quiet hours

To test on whole days instead of 4-minute clips, the camera now records the water all day. That gave the most useful trick of the project: **in an hour when nobody is out, everything detected is a mistake**. Replaying quiet hours and saving every box as "not a kite" teaches the network the spots that keep fooling it (a flag, mast tops, far-shore buildings, palm tops) without anyone labelling them. Each new model went live only if replays showed it no worse. On an unseen quiet hour, false clips went **9 → 4 → 1 → 0** over five live models. One of them got worse along the way, which is why every model is now tested on three quiet hours, three kite hours and older recordings.

## Day 5: why not let the network look everywhere?

The obvious next step was to run the CNN on every 64×64 spot of the picture, not just where the rules point. It fired on **every single check** (1,306 tracks in 16 quiet minutes, against 5), because it had only ever seen spots the rules had centred on something. It would also take **14–55 seconds per check** on the Jetson's CPU. Searching the whole picture needs a model built and trained for it.

## Days 5–6: a model that searches

The search model is a separate network that runs over the whole water area at once. It looks at the picture and at what changed in the last minute, and gives a kite score every 8 pixels: about 13,000 scores per check. On an unseen day it found **55% of the labelled kites, against 21%** for rules + CNN, including 44% of the kites that had to be added by hand.

At first it flagged everything it had never been shown. The cure was the quiet-hour trick again, in rounds: it watches quiet hours, every flag becomes a "not a kite" example, and it trains again. One round took it from **~300,000 flags in a quiet day to ~4,500**.

## Day 6: the searcher suggests, the network decides

Rather than trusting the search model alone, the two were combined. The search model suggests spots, and the proven CNN and tracking rules decide. The first try showed a blind spot: masts never move, so the rules had never offered them for labelling, and the CNN called mast tops 95% kite. Once the CNN was taught those spots, the hybrid made **0 false clips** on a quiet hour and found **39 kite tracks where the old pipeline found 24**. The same gap fixed the labelling page: the search model's spots now go into the queue too, so masts and moored hulls finally get labelled (2,580 spots from one day's pictures).

## Day 6: onto the GPU

The search model needed one more thing: speed. Converted for the Jetson's graphics chip (TensorRT, half precision), it searches the whole water area in **~50 ms**, against 14–55 seconds for the CNN crop by crop on the CPU. Its answers match the laptop's to within 1.5%. With the picture preparation tuned for the Jetson's CPU, a whole check (rules, search and CNN) takes ~0.3 s, so the detector now runs on every camera frame, twice a second, with the hybrid live and a one-line switch back to the rules alone.

## The scoreboard

| Step | Measured on | Before | After |
|---|---|---|---|
| CNN as a second opinion | false clips, boat recording | 8 | 0 |
| Looser rules + CNN | kites boxed, kite recording | 45% | 61% |
| Learning from quiet hours | false clips, unseen quiet hour | 9 | 0 |
| A dedicated search model | kites found, unseen day | 21% | 55% |
| Search model learning from quiet hours | flags in a quiet day | ~300,000 | ~4,500 |
| Hybrid: searcher suggests, CNN decides | kite tracks, kite hour | 24 | 39 |
| GPU | time to search the whole water area | 14–55 s | ~50 ms |

## What didn't work

| Tried | Why it was dropped |
|---|---|
| The "what changed" finder, live | boxed the far-shore skyline every minute or two |
| Training on one afternoon's sailboats | then missed 15–35% of kites: at 64×64 pixels a small dark kite and a sail look alike |
| Only posting clips of fast-moving objects | a far kite moves as few pixels as a sail on the horizon, so it removed both |
| Ignoring things brighter than the water | removed only ~1% of the mistakes |

## What it took

| | |
|---|---|
| Labelling | ~24 hours, ~50,000 labels, ~2,800 of them kites |
| Guiding training and testing | about as many hours again |
| Laptop computing (training, replays) | ~20 hours at ~30 W: 0.6 kWh, about A$0.18 |
| The Jetson | 5–10 W around the clock: about the same electricity as all the training |
