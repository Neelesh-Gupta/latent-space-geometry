# Latent space geometry: code for a four-part blog series

Many AI models turn an image into a short list of numbers, and then turn those numbers back into an image. All the possible lists together are called the **latent space**. This repo holds the experiments from a four-part blog series about the shape of that space. It asks what the space is, where it has holes, why straight lines through it can fail, and how to measure a path through it.

## Read the blog posts

| Part | Blog post | Code |
|---|---|---|
| 1 | [What is Latent Space? Everyone talks about it, no one really explains it](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/what-is-latent-space/) | `part1_what_is_latent_space.ipynb`, `part1_what_is_latent_space.py` |
| 2 | [Averaging pixels makes a ghost. Averaging latents makes a hybrid, until it doesn't.](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/ghosts-and-hybrids/) | `part2_ghosts_and_hybrids.ipynb`, `part2_ghosts_and_hybrids.py` |
| 3 | [The high-dimensional soap bubble: why straight lines break inside latent space](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/high-dimensional-soap-bubble/) | `part3_high_dimensional_soap_bubble.ipynb`, `part3_high_dimensional_soap_bubble.py` |
| 4 | [Straight lines are a choice: how decoders bend latent space, and how flow matching straightens it](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/straight-lines-are-a-choice/) | `part4_straight_lines_are_a_choice.ipynb`, `part4_straight_lines_are_a_choice.py` |

Each part runs by itself. The `.ipynb` file is the notebook with its saved results. The `.py` file holds the same code.

## What the code does

1. **Part 1** makes a tiny world of images, each showing one white blob, and checks that two numbers are enough to describe each image.
2. **Part 2** walks between two images through the latent space, finds holes where the model was never trained, and shows how a VAE fills most of them.
3. **Part 3** shows that random points in a high-dimensional space sit on a thin shell, so a straight line between two of them passes through an empty middle.
4. **Part 4** measures paths by how much the image really changes, finds the shortest ones, and compares them with flow matching.

## Words used here

| Word | Meaning |
|---|---|
| Latent space | The space of short number lists a model uses to describe its inputs |
| Code, `z` | One such list: one point in the latent space |
| Encoder, decoder | The part that turns an image into a code, and the part that turns a code into an image |
| AE (autoencoder) | An encoder and a decoder trained together to rebuild their input |
| VAE | An autoencoder that also adds random noise to its codes and keeps them near a standard bell curve |
| Prior | The bell curve a VAE draws its random codes from |
| KL | A score of how far the codes are from that bell curve |
| Blob World | 28 x 28 images with one white blob; only the blob's position changes |
| Holey Blob World | Blob World with no blobs near the middle of the image |
| MNIST | A public set of handwritten digits; the code uses 10,000 of them |
| Manifold | The thin sheet, inside the huge space of all possible images, where the real images lie |
| PCA | A classic method that describes data using only flat directions |
| LERP, SLERP | A walk along a straight line, and a walk along an arc |
| Geodesic | The shortest path when distance is measured by how much the image changes |
| Ghost | A frame with two dim blobs at once, which no real image shows |
| Peak | The brightest pixel of an image; every real blob reaches 1 |
| d² | Squared pixel distance from a frame to the nearest real blob image; smaller is better |
| MSE | Average squared pixel error when a model rebuilds its input |
| Judge | A small digit classifier that says how sure it is that a picture is a digit |
| Flow matching, reflow | Training a model on straight lines from noise to data, and then training it again on its own start and end points |

## How it fits together

![Four panels, one per part: a chart, holes, a shell and a ruler, joined by arrows with a question on each](results/part4_series_map.png)

*Illustration, not data. Each box is one part of the series, and each arrow carries the question that leads to the next part. The sentence on top is the idea all four share: a walk through latent space only works where the decoder was trained.*

---

## Part 1: what is latent space?

Blog post: [What is Latent Space?](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/what-is-latent-space/)

![Six model pipelines with the latent space marked in teal](results/part1_latent_in_pipelines.png)

*Illustration. Each row is one kind of AI model, read from left to right. The teal box marks its latent space. It sits in a different place in each model but does the same job.*

### Part 1, cell 1: setup

Installs fixed package versions, fixes the random seeds, and defines the blob images and the autoencoder.

### Part 1, cell 2: random noise next to blob images

Compares images of pure noise with blob images. Both are lists of 784 numbers.

![Top row: random static. Bottom row: one white blob per image](results/part1_static_noise_vs_blob_images.png)

*Generated images. The top row is random static. The bottom row is Blob World. Only the bottom row has structure, and two numbers (the blob's position) describe each of its images.*

**Result:** a noise image is on average 15.62 away from the nearest blob image. A blob image is on average only 0.18 away from its nearest neighbour.

### Part 1, cell 3: pixel distance stops growing

Slides one blob away from another and measures how different the two images become.

![A curve that rises and then goes flat after about 6 pixels](results/part1_pixel_distance_stops_growing.png)

*Measured data. Across: how far apart the two blobs are. Up: squared pixel distance. Teal is the measurement and the dashed line is the formula; they overlap. After about 6 pixels the curve is nearly flat, so pixel distance can no longer tell "far" from "very far".*

**Result:** the distance is 1.523 at 1 pixel, 24.672 at 8 pixels and 25.132 at 16 pixels. The formula's limit is 25.133.

### Part 1, cell 4: how many numbers does the data really need?

Uses a method called TwoNN, which looks at each point's two nearest neighbours to estimate how many free directions the data has.

![Three lines with different slopes, one per dataset](results/part1_intrinsic_dimension_slopes.png)

*Measured data. One colour per dataset. A steeper line means more free directions. Each set of dots should follow its straight line, and it does closely.*

**Result:** about 2 for Blob World (2.01), 3 when blob size also changes (2.99), and 13.35 for MNIST. All three use images of 784 pixels.

### Part 1, cell 5: PCA needs far more directions

Checks how many flat directions PCA needs to describe the same data.

![Left: two rising curves. Right: a ring-like cloud with colours mixed together](results/part1_pca_needs_many_directions.png)

*Measured data. Left: how much of the variation PCA captures as it uses more directions; the dotted line is 95%. Right: Blob World in PCA's best two directions, coloured by the blob's true left-right position. Blobs from opposite sides land close together in the spikes, so PCA has folded the data.*

**Result:** PCA needs 31 directions to reach 95% on Blob World, although two numbers are enough.

![A globe peeling open into a flat map](results/part1_globe_to_map.gif)

*Illustration. The teal circles are the same size on the globe. On the flat map, those near the top and bottom get stretched. Every flat map of a curved surface distorts something.*

![A rolled sheet: squashed by PCA on the left, unrolled on the right](results/part1_swiss_roll_unfold.gif)

*Illustration. The same rolled-up sheet is flattened in two ways. On the left its layers get mixed together. On the right it is unrolled cleanly. The right side is the ideal result, not the output of a trained model.*

### Part 1, cell 6: an autoencoder rebuilds the blob grid

Trains an autoencoder with a code of two numbers and checks whether the code tells you where the blob is.

![Two smooth star-shaped clouds and one folded ring](results/part1_autoencoder_rebuilds_blob_grid.png)

*Measured data. Each dot is one image placed at its code. The first panel is coloured by the blob's true left-right position and the second by its true up-down position. The colours change smoothly, so the grid is stretched but not torn. The third panel is PCA, where the colours mix.*

**Result:** looking at the 10 nearest codes predicts the blob's position with a score (R²) of 1.000 for the autoencoder and 0.921 for PCA. A perfect score is 1.

![A sheet of data in pixel space mapped to a teal region in latent space and back](results/part1_chart_pair.png)

*Illustration. The encoder lays the data out flat, and the decoder maps it back. Training only checks the teal region. Nothing controls what the decoder does in the coral region.*

### Part 1, cell 7: one number cannot describe a circle

Trains on images of a rotating clock hand. All angles together form a circle.

![Left: a curve with a sudden drop. Middle and right: closed loops](results/part1_one_number_must_tear_the_circle.png)

*Measured data. Left: with one code number, the code drops suddenly just past 265 degrees; that is the tear. Middle: with two code numbers the codes form a closed loop. Right: PCA also gives a closed loop. Colour is the true angle, and coral circles mark the fastest change.*

**Result:** at the tear, the one-number code changes 65.1 times faster than it typically does. With two numbers the fastest change is only 1.7 times the typical one.

![Twelve clock images on a circle, which is cut and straightened into a line](results/part1_chart_tear.gif)

*Illustration. Straightening a circle into a line forces one cut. Two nearly identical clock hands end up at opposite ends.*

---

## Part 2: ghosts, hybrids and holes

Blog post: [Averaging pixels makes a ghost](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/ghosts-and-hybrids/)

### Part 2, cell 1: setup

Repeats Part 1's autoencoder, and adds Holey Blob World, MNIST and a VAE whose two ingredients can be switched on and off.

### Part 2, cell 2: ghost or hybrid?

Goes from one blob to another in two ways: by averaging the pixels, and by averaging the codes.

![A curved line of real images, with a straight line cutting across it](results/part2_chord_leaves_manifold.gif)

*Illustration. The teal curve stands for all real images. Averaging pixels follows the straight coral line and gives two dim blobs. Averaging codes follows the curve and gives one sliding blob.*

![Two rows of frames and three charts comparing a ghost and a hybrid](results/part2_ghost_vs_hybrid_blob_walk.png)

*Measured data. Top row: averaging pixels gives two dim blobs halfway. Second row: averaging codes gives one sliding blob. The charts show the brightest pixel, the distance to the nearest real image, and where the sliding blob is. Coral is the pixel average and teal is the code average.*

**Result:** halfway, the pixel average has peak 0.500 and sits at d² = 6.283. The code average never goes above d² = 0.594.

### Part 2, cell 3: holes in the digit codes

Trains an autoencoder on MNIST and looks for empty areas between the codes. Then it takes two walks.

![Code maps and two rows of decoded digits](results/part2_digit_code_holes_and_two_walks.png)

*Measured data. Left: each dot is a digit's code, coloured by digit. The next two maps show emptiness; dark red is far from anything the decoder was trained on. Below are the pictures along two walks. A coral border means that step sits in an empty gap.*

**Result:** 69% of the box around the codes is empty by this test, but only 4% of 500 random walks cross a gap. Walk 2 was picked because it crosses the most empty space: 6 of its 10 frames are in a gap, and it shows a 1 that neither end asked for.

### Part 2, cell 4: walking across a hole

Trains on blobs that are never near the middle of the image, then walks straight across the empty area in the codes.

![A ring of codes with an empty cross, and the walk seen in the image](results/part2_walk_across_holey_blob_codes.png)

*Measured data. Left: every training image's code, with an empty cross in the middle and the walk as a dashed line. Right: the brightest pixel of each frame; pink is the area with no training blobs. Bottom: nine frames; the coral border marks a ghost with two blobs.*

**Result:** the brightest pixel never enters the hole (0 of 101 frames), but 21 of 101 frames show two blobs at once. The worst frame sits at d² = 7.339.

![One training step of a VAE drawn as boxes and arrows](results/part2_elbo_anatomy.png)

*Illustration of one VAE training step. The encoder gives a centre and a spread, and a random nudge picks a code nearby. Two scores are added: how well the image is rebuilt, and how far the code is from the bell curve.*

### Part 2, cell 5: which VAE ingredient does what?

Trains four models on MNIST: a plain autoencoder, noise only, KL only, and both together (the VAE).

![White dots grow into teal discs that are pulled together](results/part2_balls_tile_the_plane.gif)

*Illustration. A code on its own leaves empty space around it. A VAE turns each code into a cloud, and the KL term pulls the clouds together until they cover the dashed circle where random samples land.*

![Three panels: codes pushed apart, codes squeezed, and clouds filling a circle](results/part2_scale_pinned.png)

*Illustration. With noise only, the model pushes its codes apart and leaves gaps. With KL only, it squeezes the codes together for free. With both, the size of the code cloud settles.*

![Code clouds and generated digits for four models](results/part2_noise_and_kl_compared.png)

*Measured data. Top: where each model puts its codes, coloured by digit; note the different axis scales. Dashed coral circles show where random samples land. Bottom: 64 pictures each model makes from the same random codes.*

**Result:**

| Model | Judge's confidence in random samples | Digits covered |
|---|---|---|
| Plain autoencoder | 0.77 | 7 of 10 |
| Noise only | 0.91 | 4 of 10 |
| KL only | 0.81 | 10 of 10 |
| VAE (both) | 0.80 | 10 of 10 |
| Real digits | 0.91 | 10 of 10 |

Noise only scores high because it makes almost nothing but 2s and 3s. KL only does about as well as the VAE here, in two dimensions.

### Part 2, cell 6: the same walks in the VAE

Repeats the walks from cell 3 with the VAE.

![Two rows of digits and four hole maps](results/part2_autoencoder_vs_vae_same_walk.png)

*Measured data. Top: walk 2 in the plain autoencoder and then in the VAE; coral borders mark steps in a gap. Bottom: emptiness maps for both models in the same colours, with walk 1 dashed and walk 2 solid.*

**Result:** walk 2 has 6 of 10 frames in a gap for the autoencoder and 0 of 10 for the VAE. Only 0.5% of random-walk points fall outside every noise cloud of the VAE.

### Part 2, cell 7: the noise dial

Trains four VAEs that each expect a different amount of pixel noise, called `sigma_x`.

![Four code clouds from spread out to packed, and rebuilt digits](results/part2_pixel_noise_dial.png)

*Measured data. Left to right: more expected noise. Top: the codes crowd into the circle as their clouds grow. Bottom: eight real digits and how each model rebuilds them. The rebuilt rows look much alike.*

**Result:** from the lowest to the highest setting, the KL falls from 33.21 to 3.22, while the rebuilding error (MSE) only rises from 0.0378 to 0.0433.

### Part 2, cell 8: holes that remain

Compares where the VAE's codes really are with where it assumes they are.

![Three maps: real codes, assumed codes, and the difference](results/part2_holes_left_in_the_vae.png)

*Measured data. Left: where codes are. Middle: where the VAE assumes they are. Right: the difference. Coral marks places the VAE samples from but rarely trained on. The black outline marks places with less than a tenth of the expected codes.*

**Result:** the KL of 6.291 splits into 5.863 of information about the image and 0.427 of mismatch. 3.7% of the random samples land in the outlined holes.

---

## Part 3: the high-dimensional soap bubble

Blog post: [The high-dimensional soap bubble](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/high-dimensional-soap-bubble/)

### Part 3, cell 1: setup

Repeats Part 2's setup and digit judge, and adds LERP and SLERP.

### Part 3, cell 2: where do random points land?

Draws random points from a bell curve in 1 to 512 dimensions (`d`) and measures how far they are from the centre.

![A hump that slides right as the dimension grows](results/part3_soap_bubble_growth.gif)

*Illustration of the exact formula. As the dimension d grows, the distances move out to about the square root of d, but the hump does not get wider. The points sit on a thin shell.*

![Histograms of distances and the reason behind them](results/part3_gaussian_shell_histograms.png)

*Left: measured distances for five dimensions; dotted lines mark the square root of d. Right: formulas. The crowding (dashed) falls, the amount of room (dotted) rises, and their product (solid) peaks far from the centre.*

![A falling curve times a rising curve gives a hump](results/part3_density_times_surface.gif)

*Illustration of the formula. The dashed curve is how crowded points are, and the dotted curve is how much room there is. The solid curve is where points really land.*

**Result:** in 512 dimensions, 0 of 100,000 points come within 10 of the centre. The average distance is 22.61, and the closest point is 19.55 away.

### Part 3, cell 3: a straight line sags inward

Measures the angle between random points and follows a straight line between two of them.

![Angles, distance along a line, and likelihood along a line](results/part3_line_between_samples_sags.png)

*Measured data. Left: in 512 dimensions, two random points are almost always at a right angle. Middle: the straight line (orange) drops below the teal band where points live. Right: the bell curve still calls those points more likely.*

**Result:** halfway along, the distance is 15.99 instead of 22.63. The bell curve scores that midpoint 128.1 nats higher than the ends (nats are units of log-probability).

### Part 3, cell 4: an exact slice

Draws the flat plane that contains both points, so the picture is exact.

![An orange line cutting inside a ring and a blue arc on the ring](results/part3_chord_vs_arc.gif)

*Illustration for two points at a right angle. The teal ring is where points live. Orange takes the straight line and sinks inward; blue follows the ring.*

![The same slice from two real samples, with distances](results/part3_exact_slice_chord_and_arc.png)

*Measured data from two real 512-dimensional points. Left: orange (LERP) cuts through the pale core and blue (SLERP) stays on the ring. Right: the distance from the centre along each path.*

**Result:** LERP drops to 16.40. SLERP stays between 21.97 and 23.71.

### Part 3, cell 5: does a small VAE care?

Trains a 64-number VAE on MNIST and compares both walks.

![A radius chart and strips of digits](results/part3_mnist_vae_radius_and_walks.png)

*Measured data. Top: contrast (grey) and judge confidence (black) at different distances from the centre. Below: one direction at growing distance, then four walks, orange for LERP and blue for SLERP, with the distance under each frame. The walks look almost the same.*

**Result:** only 15 of the 64 code numbers are used. For random codes, the judge gives 0.748 at the ends, 0.699 at the LERP midpoint and 0.740 at the SLERP midpoint, so the effect is real but small.

### Part 3, cell 6: Blob World with 16 code numbers

Repeats the test on Blob World and tracks where the blob is.

![Used code numbers, distance to real images, and blob position](results/part3_blob_vae_active_units_and_pace.png)

*Measured data. First: how much each code number is used; teal is used and grey is switched off. Second: distance to the nearest real blob image along LERP (orange) and SLERP (blue). Last two: the average position of the light in each frame of one SLERP walk, and how far it moves per step.*

**Result:** 4 of 16 code numbers are used. The midpoint's d² is 2.746 for LERP and 2.073 for SLERP. The tracked position moves 0.08 to 0.61 pixels per step, but this is not the speed of one blob. The walk starts from a picture with two dim smudges, and 19 of its 41 frames show a second smudge, so the position is an average over both. Measured as the change in the whole picture, the biggest step is 2.61 times the smallest on this walk, and the median over all 300 walks is 2.81. Of 600 random starting points, 90 decode to two or more spots; none of 600 real blobs do. See `results/part3_count_smudges_and_picture_steps.txt`.

### Part 3, cell 7: Stable Diffusion's noise (optional)

Walks between two noise starting points of SD-Turbo, an image generator that uses all 16,384 numbers. The result is saved in `assets/sd/sd_turbo_strips.npz`, so the cell only loads it.

![Two rows of lighthouse pictures](results/part3_sd_turbo_lerp_vs_slerp.png)

*Generated images from one prompt and one pair of starting points. Top: the straight line turns into coloured static in the middle. Bottom: the arc gives a clean lighthouse in every frame. The number under each frame is its distance from the centre.*

**Result:** the LERP midpoint is 90.5 from the centre instead of 128.0. Pixel roughness there is 0.115, against 0.025 at the start of the walk.

### Part 3, cell 8: GPT-2 (bonus)

Measures vector lengths inside the language model GPT-2 small on one sentence.

![Vector lengths before and after a normalisation step](results/part3_gpt2_norms_around_layernorm.png)

*Measured data on a log scale. Left: vector length entering each normalisation step; grey is a typical token and coral is the first token. Right: after normalising, every vector has the same length (teal line), until the learned scaling spreads the lengths out again (black and grey).*

**Result:** right after normalising, every length is between 27.7076 and 27.7128. The exact target is 27.7128.

---

## Part 4: measuring a path

Blog post: [Straight lines are a choice](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/straight-lines-are-a-choice/)

### Part 4, cell 1: setup

Repeats the earlier setup and adds tools that measure and shorten paths.

### Part 4, cell 2: the true ruler

Measures how fast a perfect blob image changes when the blob moves.

![A flat square map and two curves](results/part4_true_blob_ruler_is_flat.png)

*Measured data. Left: how fast the image changes for every blob position; it is nearly the same everywhere inside the dashed training square. Right: sliding a blob (teal) gets longer with distance, while fading one blob into another (coral) levels off.*

**Result:** at 16 pixels apart, sliding has length 20.05 and fading has length 5.01. Fading is the shorter route in pixels, even though its frames are ghosts.

### Part 4, cell 3: the decoder's ruler

Measures the same thing for Part 1's autoencoder.

![Equal circles on a globe, then unequal ellipses on a star-shaped cloud](results/part4_tissot_field.gif)

*The globe is an illustration; the ellipses are measured. Equal circles on a globe become unequal on a flat map. In the same way, equal image changes become ellipses of unequal size in the latent space.*

![A bright-centred map, ellipses, and a scatter plot](results/part4_learned_ruler_and_tissot_ellipses.png)

*Measured data. Left: how fast the image changes at each code; bright is fast. Middle: each ellipse marks steps that change the image by the same amount. Right: the stretching predicted from the blob's motion against the stretching measured; the dots follow a line close to the dashed one.*

**Result:** the stretching varies by a factor of 7.7 across the codes. The prediction follows it with a correlation of 0.996 (on a log scale). The true data is flat, so the unevenness comes from the model's map.

### Part 4, cell 4: shortest paths as rubber bands

Pins a path at both ends and lets it relax until it is as short as possible in the image.

![A rubber band relaxing on a map while blob positions even out](results/part4_rubber_band_geodesic.gif)

*Drawn from measured start and end paths; the steps in between are blended. The straight path (orange) relaxes into the shortest one (green). On the right, nine blob positions go from uneven to even.*

![Energy, paths in the codes, paths in the image, and steps per frame](results/part4_rubber_band_paths_between_blobs.png)

*Measured data for two pairs of blobs. From left: the band's energy falling; the straight paths (orange) and shortest paths (green) in the codes; the blob's route in the image, where dashed lines are perfectly straight; and how far the blob moves per step for the first pair. For the second pair, the green path runs in along the lower-left arm, passes near the bright centre, and turns up.*

**Result:**

| Blob pair | Path | Steps (pixels) | Unevenness (0 is perfectly even) | Strays from a straight line (pixels) |
|---|---|---|---|---|
| Part 2's pair | LERP | 0.13-1.17 | 0.78 | 0.98 |
| Part 2's pair | Geodesic | 0.32-0.39 | 0.04 | 0.11 |
| Off-axis pair | LERP | 0.14-0.57 | 0.41 | 2.63 |
| Off-axis pair | Geodesic | 0.28-0.33 | 0.04 | 0.55 |

### Part 4, cell 5: Part 3's walk, looked at again

Repeats Part 3's uneven walk, looks at its frames, and tries a shortest path.

![Positions, brightness, pace and three strips of frames](results/part4_part3_walk_revisited.png)

*Measured data. The charts show the average position of the light, the brightest pixel, and the movement per step. In the strips, Part 3's model (top two rows) starts with two dim smudges and not with one blob. The sharper model from cell 3 (bottom row) shows one clear blob that moves evenly.*

**Result:** Part 3's walk starts at peak 0.21, where a real blob has 1. In 19 of its 41 frames there is a second smudge at least 40% as bright as the first, so its "position" is often an average of two places. With Part 3's model, the shortest path is just as uneven (0.93). With the sharp model, the unevenness is 0.05 and no frame shows two blobs. The counts are in `results/part4_count_blobs_in_part3_walk.txt`.

### Part 4, cell 6: going around a hole

Returns to Part 2's hole. First it finds the shortest path with the plain decoder. Then it adds a measure of how unsure the decoder is.

![An uncertainty map, three routes, and three strips of frames](results/part4_uncertainty_routes_around_hole.png)

*Measured data. Left: pale means the model has seen data there and dark red means it has not. Orange is LERP, black dashes are the plain shortest path, and green is the shortest path once uncertainty counts. Right: the brightest pixel in each frame; where a line crosses the pink disc, it only joins two separate positions. Strips: coral borders mark ghosts.*

**Result:**

| Path | Frames with two or more blobs | Worst d² |
|---|---|---|
| LERP | 10 of 49 | 6.232 |
| Plain shortest path | 32 of 49 | 9.848 |
| Shortest path with uncertainty | 0 of 49 | 0.474 |

### Part 4, cell 7: do shortest paths matter for digits?

Compares straight and shortest paths for 20 pairs of digits in Part 2's VAE.

![Two maps, a histogram, and two strips of digits](results/part4_mnist_geodesic_savings.png)

*Measured data. Left: Part 2's map of empty areas. Middle: how fast the image changes. Right: how much the shortest path saves for 20 pairs; most are close to 1, which means almost no saving. Strips: the pair with the biggest saving.*

**Result:** the straight path is typically 1.012 times as long as the shortest one, and at most 1.169 times. The shorter path does not look better: the judge gives 0.795, against 0.810 for the straight path.

![Two latent spaces inside an image generator](results/part4_two_latents_in_sd.png)

*Illustration. An image generator has two latent spaces: the noise it starts from (Part 3's shell) and the compressed image it decodes (Parts 2 and 4).*

### Part 4, cell 8: flow matching

Trains a small model on straight lines from noise to two moon shapes, then trains it again on its own start and end points (reflow).

![Crossing lines, curved paths, then straight strokes](results/part4_crossing_lines_curve.gif)

*Drawn from the trained models. Straight training lines cross, so the paths the model learns bend. After reflow the paths are nearly straight.*

![Training lines, curved paths, straight paths, and quality against steps](results/part4_flow_matching_and_reflow.png)

*Measured data. From left: straight training lines; the paths the model follows; the paths after reflow; and how far the generated points are from the real shape (lower is better) for different numbers of steps.*

**Result:** with one step, the distance to the real shape is 0.907 before reflow and 0.054 after. Before reflow, 16 steps are needed to get within 1.5 times the 100-step score; after reflow, one step is enough.

---

## Limits

- The worlds are small on purpose. Blob World has two hidden numbers, and most models use a code of only two numbers. Larger models can behave differently.
- Each main result is one run with one fixed seed on one laptop (Windows, CPU). Numbers can change slightly on another machine.
- The KL-only model does nearly as well as the VAE here. That is a result for two dimensions only.
- The digit judge is right on 92.8% of unseen digits, so it is a rough referee.
- The Stable Diffusion test uses one model, one prompt and one pair of starting points. The GPT-2 test uses one sentence.
- In Part 4, cell 6, going around the hole depends on the settings. With 256 clusters the path goes around. With 64 clusters the straight path still wins and shows 33 ghost frames. See `results/part4_tune_decoder_uncertainty.txt`.
- The shortest paths in Part 4 come from a local search. The hole test tries three starting paths and keeps the best, but a shorter path could still exist.
- The shortest path is shortest by the decoder's own measure. If the decoder draws poor images, the path can be poor too.

## Extra checks

These scripts are not needed for the main results. Each one ran in full from this repo, and its printed output is saved in `results/` under the same name.

| Script | What it checks |
|---|---|
| `checks/part1_measure_clock_hand_tear.py` | Where exactly Part 1's one-number code tears, and a few small calculations |
| `checks/part1_try_autoencoder_seeds_and_clock_ring.py` | Part 1's autoencoder with other random seeds, and the clock hand with one and two code numbers |
| `checks/part2_try_long_training_and_more_pixel_noise.py` | Part 2's empty-gap rate, the KL-only model and the VAE trained for 200 rounds, and two more noise settings |
| `checks/part3_count_smudges_and_picture_steps.py` | How many smudges Part 3's walk shows, how unevenly the whole picture changes per step, and how often random codes decode to two spots |
| `checks/part4_compare_blob_position_and_pairs.py` | Two ways to locate a blob, and the shortest path for six pairs of blobs |
| `checks/part4_inspect_part3_walk_and_holey_codes.py` | What Part 3's walk really shows, and how far Part 2's walk strays from the training codes |
| `checks/part4_count_blobs_in_part3_walk.py` | How many blobs each frame of Part 3's walk shows |
| `checks/part4_tune_decoder_uncertainty.py` | Part 4's uncertainty with three different settings |

## Files

| Path | What it holds |
|---|---|
| `part1_what_is_latent_space.ipynb` and `.py` | Part 1 code; the notebook includes its results |
| `part2_ghosts_and_hybrids.ipynb` and `.py` | Part 2 code; the notebook includes its results |
| `part3_high_dimensional_soap_bubble.ipynb` and `.py` | Part 3 code; the notebook includes its results |
| `part4_straight_lines_are_a_choice.ipynb` and `.py` | Part 4 code; the notebook includes its results |
| `results/` | Every plot, diagram and animation, plus printed results. File names start with the part number |
| `animations/` | Code and data for the animations (Manim), and editable diagrams (Excalidraw) |
| `checks/` | Extra scripts that test claims or try other settings. The main code does not need them |
| `assets/sd/sd_turbo_strips.npz` | Saved Stable Diffusion pictures for Part 3, cell 7 |
| `requirements.txt` | Package versions |

## Run it

You need Python 3.11.

```
pip install -r requirements.txt
jupyter notebook
```

Open one of the four notebooks from the repo folder and run all its cells. The first run downloads MNIST into `data/`. Part 3 also downloads GPT-2 small, about 0.5 GB.

The `.py` files use notebook cells (`# %%`) and the `%pip` command. Open them in VS Code and run them cell by cell, or use the notebooks. Plain `python` cannot run them.

On the laptop used here, Parts 1 to 4 took about 4, 5, 1.5 and 4 minutes. Part 4 took about 13 minutes when the laptop was busy.

To run a check from the repo folder:

```
python checks/part1_measure_clock_hand_tear.py
```

To render an animation, install Manim and LaTeX first:

```
manim render -qm animations/part4_rubber_band_geodesic.py RubberBandGeodesic
```
