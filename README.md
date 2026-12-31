# Adapting a camera-only driving policy to snow with synthetic driving data from NVIDIA Cosmos 3


This mini project documents my attempt at post-training the camera-driving policy model Alpamayo 2 Edge from NVIDIA ([model card](https://huggingface.co/nvidia/Alpamayo2-Edge)) with synthetic snow drives in a sim2real application: it is notoriously hard to collect drives in hazardous conditions for training data, so the hope is that simulation provides an answer to this bottleneck and support self driving in cities like Toronto where snow is common. 

NVIDIA Cosmos 3 is the world model here: I used Cosmos3-Nano, as released, to turn clear drives into snow, and post-trained a driving model on those clips. The driving model, NVIDIA's Alpamayo 2 Edge, is itself built on Cosmos 3 Edge ([model card](https://huggingface.co/nvidia/Alpamayo2-Edge)). 

I built the whole loop to test whether that helps on real snow: data, training, open-loop evaluation and closed-loop simulation (done via [AlpaSim](https://github.com/NVlabs/alpasim), NVIDIA's newly released platform for closed-loop autonomous driving evaluation).

![Closed loop on a reconstructed snow road: three models drive the same scene side by side, camera view above a top view](docs/media/closed_clip1_normal.gif)

[Download mp4](docs/media/closed_clip1_normal.mp4?raw=true). Reconstructed scene, one of 10 runs, other cars replay their recorded paths and do not react. 

Footage from the [Boreas dataset](https://www.boreas.utias.utoronto.ca/#/boreas) (Burnett et al., 2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified: resized, overlaid, restyled with NVIDIA Cosmos 3, or reconstructed.

## TL;DR

- After adapting the Alpamayo driving model to the Boreas dataset's camera configuration, I rendered 269 snow clips from clear drives of the Boreas dataset with NVIDIA Cosmos 3 (Cosmos3-Nano) and used 142 of them to post-train the model for driving on the same route in snowy conditions. 
- My results compare three models: (1) Alpamayo adapted purely to camera configuration (no-snow); (2) Alpamayo adaptation + synthetic snow driving post-train  (sim2real) and (3) Alpamayo + synthetic snow driving post-train + limited real snow post-train (sim2real + real snow). 
- In open-loop evaluation on the snow test drive, neither snow model showed a statistically significant gain over the no-snow model. sim2real's path error was 0.004 m lower (95 % CI of the gain [-0.001, 0.013]); sim2real + real snow's was 0.003 m higher ([-0.006, 0.002]) ([results](results/open_loop/results.md)).
- We observe the same absence of significant gains from sim2real in closed loop evaluation, alongside the fact that all three models hit a car planted in their lane, in every planted-car scenario on both clips ([results](results/closed_loop/table.csv)).
- The evidence is small: one training seed, 3 road pieces in open loop, 2 adjoining clips in closed loop (10 runs per model and clip for the normal drive, one for each other scenario). The main follow-up is a more thorough training method that keeps the original model's ability to avoid cars, then a larger test.

## What I built

| Area | What I did | Code |
|---|---|---|
| Synthetic data from a world model | Turned clear drives into snow with NVIDIA Cosmos 3 (Cosmos3-Nano) | [planning](src/boreas_cosmos_diffusion/synthesize.py), [transfer](src/boreas_cosmos_diffusion/transfer_client.py) |
| Imitation learning | Predict the human driver's next 6.4 s of waypoints from a front camera and past poses | [dataset adapter](src/boreas_cosmos_diffusion/alpamayo_adapter.py) |
| Two-stage post-training of a driving VLA | LoRA on NVIDIA Alpamayo 2 Edge: Boreas adaptation first, then snow only | [LoRA](src/boreas_cosmos_diffusion/lora.py), [training loop](src/boreas_cosmos_diffusion/train_loop.py) |
| Data pipeline | Streamed download, labels from poses, road segments, data splits | [data prep](src/boreas_cosmos_diffusion/data_prep.py), [splits](src/boreas_cosmos_diffusion/splits.py) |
| Open-loop evaluation | Path error and pace ratio with paired intervals | [metrics](src/boreas_cosmos_diffusion/metrics.py), [eval](src/boreas_cosmos_diffusion/eval.py) |
| Closed-loop simulation | Rebuilt Boreas drives as AlpaSim scenes and added my own driver | [scene builder](scripts/sim/build_scene.py), [driver](scripts/sim/boreas_edge_driver/) |
| Car detection for simulation | AlpaSim needs the other cars' tracked boxes and has no detector, so I added CenterPoint and a tracker | [detector](scripts/sim/detect_vehicles.py), [tracker](scripts/sim/vehicle_tracks.py) |
| Evaluation rigour | Locked test data, a settings hash check, checks on what each model trained on | [data checks](src/boreas_cosmos_diffusion/training_data_checks.py), [tests](tests/) |

## Question, dataset and experiment design

Can simulated snow drives made by NVIDIA Cosmos 3 adapt a camera-only driving policy to real snow driving conditions?

**Dataset.** [Boreas](https://www.boreas.utias.utoronto.ca/#/boreas) ([Burnett et al., 2023](https://arxiv.org/abs/2203.10168)) was recorded in Toronto by driving a repeated route over the course of one year, in sun, rain and snow. Here a drive, or recording, means one trip around that route on one day. So the weather changes while the road stays the same, which makes a clear-to-snow comparison possible. The route is about 8 km long ([segments](configs/segments.yaml)).

The models see one front camera and the past vehicle poses. Poses also give the labels.

**Division by drive.** Each drive has one role ([splits](configs/splits.yaml)). One drive is the exception, with one role per road segment (see the safeguards below).

| Role | Drives |
|---|---|
| Clear training (stage 1) | 6 |
| Clear validation | 1 |
| Source for Cosmos 3 snow | 3 |
| Real-snow training pool | 1 (2021-01-26-11-22, train segment) |
| Real-snow validation | 1 |
| Test | clear 2021-09-02-11-42; snow 2021-01-26-11-22 (held-out segment only) |

**Division by road position.** The route goes out and comes back.

![Map of the Boreas route, both driving directions drawn side by side: most of it is the train segment, one stretch in one direction is held out, with a buffer at each of its ends](docs/media/segment_map.png)

The two directions are drawn apart for visibility ([script](scripts/make_segment_map.py)).

A fixed stretch of the route is **held out**: no model trains on it, and a buffer separates it from the **train segment** ([segments](configs/segments.yaml), [code](src/boreas_cosmos_diffusion/segments.py)). 

**Synthetic data.** Cosmos3-Nano turns clips from the 3 source drives into snow, guided by their depth, with one of three pooled prompts per clip ([config](configs/synthetic.yaml)). Clips of the clear validation drive are turned into snow too; those are used only to choose a checkpoint. Each snow clip reuses the trajectory of its clear source, slowed by a factor from published ranges, which reflects more cautious driving behaviors expected in hazardous conditions ([trajectory.yaml](configs/trajectory.yaml)). NOTE: the sim2real model deliberately uses no driving trajectory from real snow; I wanted to reflect true simulation, where all elements of training data are conjectured based on existing research. Only the sim2real + real snow model trains on some real snow driving.

```mermaid
flowchart LR
  clear["Clear drives"] --> stage1["Stage 1: no-snow"]
  source["Other clear drives"] --> cosmos["NVIDIA Cosmos 3: snow transfer"]
  cosmos --> synthetic["Stage 2: sim2real"]
  stage1 --> synthetic
  stage1 --> real["Stage 2: sim2real + real snow"]
  cosmos --> real
  realsnow["Real snow drive"] --> real
  stage1 --> evaluation["Open-loop and closed-loop tests on real snow"]
  synthetic --> evaluation
  real --> evaluation
```

Three models are tested ([config](configs/eval.yaml)):

- **No-snow** stage 1, adapting Alpamayo to Boreas camera configuration
- **sim2real**: stage 1 checkpoint, post-trained with synthetic snow drives generated via Nvidia Cosmos 3.
- **sim2real + real snow:** stage 1 checkpoint, post-trained with the same synthetic snow drives plus 10 % of the real-snow driving data.

Design safeguards:

- Validation and test use whole held-out drives ([splits](src/boreas_cosmos_diffusion/splits.py)). The exception: the sim2real + real snow model trained on the train segment of the snow test drive and is tested on its held-out segment.
- Test data stays locked until every checkpoint is chosen ([eval](src/boreas_cosmos_diffusion/eval.py)).
- I changed the snow test drive once, after seeing the open-loop scores of the first one, because its road turned out to be bare. [Both results are published](results/open_loop/bare_road_test/results.md).
- For open loop evaluation, I used paired statistics (over pieces of drive) ([derived metrics](src/boreas_cosmos_diffusion/derived_metrics.py)).

Due to limited compute, I could only execute one training seed, two closed-loop clips, and snow doses of 5 % and 10 % in training.


## Models and training

The base model is NVIDIA's Alpamayo 2 Edge, a driving vision-language-action model. I train a LoRA adapter of rank 32 on its language model, projector and action head. The base weights stay frozen. Settings are in [train.yaml](configs/train.yaml).

| | Stage 1 | Stage 2 |
|---|---|---|
| Data | Clear drives | Snow only: NVIDIA Cosmos 3 snow, or Cosmos snow plus real |
| Starting weights | Alpamayo 2 Edge | Alpamayo 2 Edge with the stage-1 adapter merged and frozen |
| Steps | 64980 | 17496 |
| Checkpoint chosen on | Clear validation drive | sim2real model: Cosmos snow version of the clear validation drive. sim2real + real snow model: real-snow validation drive |

Stage 2 starts from a merged and frozen stage-1 adapter with a new adapter on top. So every snow model starts from the same no-snow driver.

## Synthetic snow with NVIDIA Cosmos 3

NVIDIA Cosmos3-Nano, used as released, repaints a clear video as snow, guided by its depth to keep the scene layout. Three prompts are pooled ([config](configs/synthetic.yaml)):

1. "Bright daytime, light snowflakes visible near and far, continuous thin white snow covers most of the road, two darker tire tracks, faint lane markings, snow along roadsides."
2. "Bright daytime, fresh snow covers the road; hidden markings, two darker compacted tracks per lane, curbs and low snowbanks define edges; moderate visible flakes fall near and far."
3. "Bright daytime, deep snow covers the entire road; packed, slightly grey tire tracks follow lanes, plowed snowbanks on both edges define its shape; heavy visible flakes fall near and far."

![A clear source clip on a curve beside three Cosmos 3 snow versions of it](docs/media/synthetic_snow_curve.gif)

[Download mp4](docs/media/synthetic_snow_curve.mp4?raw=true). Clear source beside Cosmos snow from the 3 prompts. These are prompt-trial clips, not training clips.

![A clear source clip on a straight road beside three Cosmos 3 snow versions of it](docs/media/synthetic_snow_straight.gif)

[Download mp4](docs/media/synthetic_snow_straight.mp4?raw=true). Prompt-trial clips again. Visible artefacts across these trials include lost lane markings, near-black trees and invented objects.

People drive slower in snow. So the trajectories of Cosmos snow clips are slowed by a factor drawn from published ranges ([trajectory.yaml](configs/trajectory.yaml)): 7 to 15 % slower for prompt 1 (light snow), and 25 to 40 % slower for prompts 2 and 3 (heavier snow). The ranges come from three traffic reports:

- **Light snow, 7 to 15 %:** [Agarwal, Maze and Souleyrette (2005)](https://cwims.intrans.iastate.edu/wp-content/uploads/2018/03/weather_impacts.pdf) measured that freeway traffic around Minneapolis-St. Paul slowed by 7 to 9 % in light snow and 11 to 15 % in heavy snow.
- **Heavier snow, from 25 %:** [Martin, Perrin, Hansen and Quintana (2000)](https://rosap.ntl.bts.gov/view/dot/64662/dot_64662_DS1.pdf) measured a 25 % slowdown on wet, slushy streets in Salt Lake City, and recommend planning traffic signals for speeds 30 % below dry conditions.
- **Heavier snow, up to 40 %:** [Goodwin (2002)](https://web.archive.org/web/2020/https://ops.fhwa.dot.gov/weather/best_practices/ArterialImpactPaper.pdf), a literature review, reports a Minnesota study by Maki (1999) in which average speed on a road with traffic signals fell by 40 % in snowstorms with three or more inches of snow.

In total, 269 snow clips of Boreas were rendered: 142 were used for training, 54 for choosing checkpoints, and 73 were rejected for visual artifacts.

## Open-loop results

![Planned paths of the three models drawn on recorded snow video](docs/media/open_loop_snow.gif)

[Download mp4](docs/media/open_loop_snow.mp4?raw=true). Plans are drawn on recorded video and never move the car. Dots are 0.5 s apart; the ringed dot is at 2 s. The test clip was fixed before scoring, and never used for any training or validation/checkpoint selection. My metrics are as follows:

- **Path error (primary):** mean distance from the planned points to the path the human drove. Driving slower on the same path costs nothing. Lower is better.
- **Pace ratio:** distance planned along that path divided by the human's. 1.0 is human pace.
- **ADE:** distance to the human's position at the same moment. It penalises slowing down.
- **95% CI for path error**: derived via paired bootstrapping sampling (n = 1000).

Snow test, held-out segment, first 2 s, 305 frames in 3 pieces ([metrics](results/open_loop/metrics.csv), [derived](results/open_loop/derived_metrics.csv)). 

| Model | Path error (m) | Path error gain over no-snow (m), 95 % CI | Pace ratio | ADE (m) |
|---|---|---|---|---|
| No-snow | 0.044 | reference | 0.985 | 0.213 |
| sim2real| 0.040 | 0.004 [-0.001, 0.013] | 0.982 | 0.218 |
| sim2real + real snow | 0.047 | -0.003 [-0.006, 0.002] | 0.982 | 0.216 |

Neither snow model gave a statistically significant gain on the real-snow test.

## Closed-loop results in AlpaSim

A recorded drive becomes a scene in four steps: convert camera, lidar and poses to NVIDIA's NCore format, detect cars in the lidar, reconstruct with NuRec, and run it in AlpaSim with my driver ([guide](docs/CLOSED_LOOP.md)). The car then moves where the model's plan takes it, and the camera image follows.

AlpaSim replays the other cars but has no car detector: it needs their tracked boxes as input, and the hand-labelled Boreas boxes I found cover a different drive. So I adapted CenterPoint, a pretrained lidar detector, to Boreas without retraining and wrote a tracker that turns its boxes into car paths ([detector](scripts/sim/detect_vehicles.py), [tracker](scripts/sim/vehicle_tracks.py)). These boxes from CenterPoint's predictions helped with AlpaSim's scene reconstruction of moving objects.

### Normal snow drive

Each model drives the same reconstructed snow road, and I compare it with what the human driver did there. I use three scores. Two are AlpaSim's own. The third, marked †, is my own, because progress alone cannot tell a slow car from one that left the path.

| Score | Source | Plain meaning | Better |
|---|---|---|---|
| **Progress** (`progress`) | AlpaSim | How far did the car get before scoring stopped? Share of the human's full route covered when scoring ended | Higher, 100 % is the full route |
| **Route completed †** (`route_completed`) | My own ([code](scripts/sim/closed_loop_metrics.py)) | Did the car get through the first part safely? Share of a shorter route covered before it left the path or had a front or side collision. The finish line is where the human was halfway through the time after the model takes over, so a car at half the human's pace can still reach it | Higher, 100 % is the finish line |
| **Distance to path** (`dist_to_gt_trajectory`) | AlpaSim | The furthest the car got from the human's path | Lower |

AlpaSim's scoring stops once the car is 4 m from the path or touches another car, even if it is hit from behind. A car that is slower than the human also gets less progress, because the run ends when the recording ends. Route completed uses the same 4 m limit, but being hit from behind does not lower it, and neither does driving slower, down to half the human's average pace. It ignores everything after the finish line (66.2 m on clip 1, 47.4 m on clip 2).

![Closed loop first clip: three models on the same reconstructed road](docs/media/closed_clip1_normal.gif)

[Download mp4](docs/media/closed_clip1_normal.mp4?raw=true). **Clip 1.** Reconstructed scene, one of 10 runs, other cars replay and do not react. In this run, the sim2real model falls behind the recorded car. The sim2real + real snow model drifts to the right and passes 4 m from the path at 6.6 s.

![Closed loop second clip: three models on the same reconstructed road](docs/media/closed_clip2_normal.gif)

[Download mp4](docs/media/closed_clip2_normal.mp4?raw=true). **Clip 2.** Reconstructed scene, one of 10 runs, other cars replay and do not react. At this intersection the recorded driver also slows to a crawl and stops. In this run, the sim2real model slows too and stays closer to the path than in any of its other nine runs. The other two drive on.

| Model | Progress, clip 1 | Progress, clip 2 | Route completed †, clip 1 | Route completed †, clip 2 | Distance to path, clip 1 | Distance to path, clip 2 |
|---|---|---|---|---|---|---|
| No-snow | 97 % ± 4 % | 100 % ± 0 % | 100 % ± 0 % | 100 % ± 0 % | 4.1 m ± 0.5 m | 4.2 m ± 0.1 m |
| sim2real | 61 % ± 9 % | 100 % ± 1 % | 96 % ± 9 % | 100 % ± 0 % | 3.5 m ± 0.3 m | 3.1 m ± 1.1 m |
| sim2real + real snow | 31 % ± 5 % | 100 % ± 0 % | 74 % ± 13 % | 100 % ± 0 % | 4.0 m ± <0.1 m | 4.1 m ± 0.1 m |

† My own score; the others are AlpaSim's. The margins of error are my calculation for all three.

Mean ± 95 % margin of error over 10 runs per model and clip, which differ only in the random seed. The margin is t × SD / √n (Student's t, n = 10, t = 2.262). It covers seed-to-seed variation on these two clips only, not other roads, days or training seeds. All runs, medians and ranges: [closed-loop runs in detail](docs/CLOSED_LOOP_RUNS.md).

- **No-snow** covered the full route in 7 of 10 runs on clip 1 and in all 10 on clip 2. The other three ended when the car touched another car: it hit a car in front once and was hit from behind twice. In the full-route runs it passed 4 m only after the end of the recorded path. It reached the finish line in all 20 runs.
- **sim2real** fell behind the human in 9 of 10 runs on clip 1, which is why its progress is low there. In the other run it left the path early. It still reached the finish line in 9 of 10 runs there, so its low progress mostly means slow driving. On clip 2 its largest distance to the path varied from 0.1 m to 4.2 m between runs.
- **sim2real + real snow** left the path early in all 10 runs on clip 1, in 8 of them before the finish line. On clip 2 it covered the full route in all 10, and passed 4 m only after the end of the path.

On clip 1, the no-snow model had higher progress in every run than either snow model had in any run. On clip 2, neither progress nor route completed separates the models. Two clips do not show which model is better in general ([runs](results/closed_loop/normal_drive_runs.csv)).

### What if something goes wrong?

I then changed the same scenes to ask two questions. What if a car is stopped in the model's lane? What if the car ahead brakes hard? The human driver never faced these situations, so there is no human drive to compare with. I only ask whether the model avoids the car.

![Closed loop with a stopped car in the lane: all three models hit it](docs/media/closed_clip1_stopped_car.gif)

[Download mp4](docs/media/closed_clip1_stopped_car.mp4?raw=true). **A car is stopped in the model's lane.** All three models hit it, 1.0 s after they take over ([times](results/closed_loop/after_scored_route.txt)).

![Closed loop with a car ahead that brakes hard: all three models hit it, the no-snow model at the lowest speed](docs/media/closed_clip2_braking_car.gif)

[Download mp4](docs/media/closed_clip2_braking_car.mp4?raw=true). **The car ahead brakes hard.** All three models hit it, 5.6 to 7.0 s after they take over ([times](results/closed_loop/after_scored_route.txt)).

The simulator keeps running after contact, so a model can drive on through the other car. Only the no-snow model stays behind the braking car. The table shows one run per model and clip. The speed at impact is my own measure, computed from AlpaSim's output.

| Speed at impact | Stopped car, clip 1 | Stopped car, clip 2 | Braking car, clip 1 | Braking car, clip 2 |
|---|---|---|---|---|
| No-snow | 4.8 m/s | 7.1 m/s | 6.6 m/s | 1.7 m/s |
| sim2real | 4.8 m/s | 7.6 m/s | 6.7 m/s | 4.2 m/s |
| sim2real + real snow | 4.9 m/s | 7.5 m/s | 7.0 m/s | 3.8 m/s |

Unfortunately, this way of training did not help in hazardous scenes like these two: every model hit the car, on both clips ([runs](results/closed_loop/results.csv)).

**Possible causes.** I have not tested these.

- **Too much route memorization.** All my training data comes from one route. The models may have learned to follow that route so strongly that it overwrote an ability to avoid cars that Alpamayo may have had before. This would mean I overtrained. The no-snow model hits the cars too, so it would have started in stage 1, before any snow. I did not run the original Alpamayo in these scenes, so I cannot confirm that it would have avoided the car.
- **Hard scenes.** On clip 1 the stopped car is hit after only 1.0 s, and it looks blurry in the reconstruction.

In total, I tested 6 scenarios, and all associated videos are in the [gallery](docs/VIDEOS.md).

| Scenario | Clip 1 | Clip 2 |
|---|---|---|
| Normal | [video](docs/VIDEOS.md#normal-drive) | [video](docs/VIDEOS.md#normal-drive) |
| Stopped car | [video](docs/VIDEOS.md#stopped-car) | [video](docs/VIDEOS.md#stopped-car) |
| Braking car | [video](docs/VIDEOS.md#braking-car) | [video](docs/VIDEOS.md#braking-car) |
| Slippery road | [video](docs/VIDEOS.md#slippery-road) | [video](docs/VIDEOS.md#slippery-road) |
| Stopped car, slippery road | [video](docs/VIDEOS.md#stopped-car-on-a-slippery-road) | [video](docs/VIDEOS.md#stopped-car-on-a-slippery-road) |
| No other cars | [video](docs/VIDEOS.md#no-other-cars) | [video](docs/VIDEOS.md#no-other-cars) |

## Limitations

Most limitations to this mini project were due to a lack of compute resources. With more resources, more runs and more extensive finetuning can be conducted to enhance statistical validity of the results:

- There is one training seed, so the variation between training seeds is unknown.
- The open-loop snow test has 3 pieces of one drive.
- The closed-loop test has 2 adjoining clips of one continuous stretch. The normal drive has 10 runs per model and clip; the other scenarios have one.
- The held-out segment is mostly the same streets driven the other way.
- No test checks whether the snow models lost clear-weather driving.
- Other cars in simulation replay their recorded paths and do not react.
- The other cars come from a detector, so some may be missing or false.
- Rendered views break up far from the recorded path.

## Next steps

The pipeline and the design are in place. The hazard results suggest that the training method should change first, then the scale. In each list, the step that would remove the most uncertainty comes first.

**Better training, to prevent route memorization:**

1. Run the original Alpamayo in the same hazard scenes, to see whether my training removed an ability it had.
2. Train for fewer steps, and choose checkpoints on hazard scenes from validation drives as well as on path error.
3. Mix in drives from other routes, and examples of braking and avoiding cars.

**With more compute, using the existing code:**

1. Train more seeds.
2. Run more and longer closed-loop clips, and repeat the planted-car scenes.

**Needs new data or design:**

1. Collect more snow-covered drives, with more curves.
2. Check that each planted-car scene can be solved at all.

## Reproduce

```bash
git clone https://github.com/nangokosu/boreas-cosmos-snow-sim.git
cd boreas-cosmos-snow-sim
uv venv -p python3.11 && uv sync --extra dev
```

Training, synthesis with NVIDIA Cosmos 3 and simulation need Linux x86_64 with an NVIDIA GPU.

- [Reproduce training and open-loop results](docs/REPRODUCING.md)
- [Run the closed loop](docs/CLOSED_LOOP.md)

Trained adapters and reconstructed scenes are not published.

## Citations, acknowledgements and licences

- **Code:** Apache-2.0 ([LICENSE](LICENSE)).
- **Boreas data:** thank you to Keenan Burnett, David J. Yoon, Yuchen Wu, Andrew Zou Li, Haowei Zhang, Shichen Lu, Jingxing Qian, Wei-Kang Tseng, Andrew Lambert, Keith Y.K. Leung, Angela P. Schoellig and Timothy D. Barfoot. "Boreas: A Multi-Season Autonomous Driving Dataset", International Journal of Robotics Research (IJRR), 2023, [doi:10.1177/02783649231160195](https://doi.org/10.1177/02783649231160195) ([dataset](https://www.boreas.utias.utoronto.ca/#/boreas), [paper](https://arxiv.org/abs/2203.10168)). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images here were modified: resized, overlaid, restyled and reconstructed.
- **[pyboreas](https://github.com/utiasASRL/pyboreas) devkit:** BSD 3-Clause.
- **NVIDIA Cosmos 3:** [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano), [technical report](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf). OpenMDW-1.1.
- **NVIDIA Alpamayo 2 Edge**, built on Cosmos 3 Edge: [model card](https://huggingface.co/nvidia/Alpamayo2-Edge), [code](https://github.com/NVlabs/alpamayo2-edge), [recipes](https://github.com/NVlabs/alpamayo-recipes). Weights OpenMDW-1.1, code Apache-2.0.
- **[AlpaSim](https://github.com/NVlabs/alpasim):** Apache-2.0. My [road-grip patch](scripts/sim/alpasim_patches/road_grip.patch) modifies AlpaSim files and keeps NVIDIA's notices.
- **NuRec:** used under the NVIDIA Software License Agreement; nothing of it is redistributed here. NVIDIA does not endorse this work.
- **CenterPoint** car detector ([paper](https://arxiv.org/abs/2006.11275)): the checkpoint card says Apache-2.0. It was trained on nuScenes, whose terms you should check.

<details>
<summary>BibTeX</summary>

```bibtex
@article{burnett_ijrr23,
author = {Keenan Burnett and David J Yoon and Yuchen Wu and Andrew Z Li and Haowei Zhang and Shichen Lu and Jingxing Qian and Wei-Kang Tseng and Andrew Lambert and Keith YK Leung and Angela P Schoellig and Timothy D Barfoot},
title ={Boreas: A multi-season autonomous driving dataset},
journal = {The International Journal of Robotics Research},
volume = {42},
number = {1-2},
pages = {33-42},
year = {2023},
doi = {10.1177/02783649231160195},
}

@software{alpasim_2025,
  author       = {
    NVIDIA and
    Yulong Cao and
    Riccardo de Lutio and
    Sanja Fidler and
    Guillermo Garcia Cobo and
    Zan Gojcic and
    Maximilian Igl and
    Boris Ivanovic and
    Peter Karkus and
    Janick Martinez Esturo and
    Marco Pavone and
    Aaron Smith and
    Ellie Tanimura and
    Michal Tyszkiewicz and
    Michael Watson and
    Qi Wu and
    Le Zhang
  },
  title        = {AlpaSim: A Modular, Lightweight, and Data-Driven Research Simulator for Autonomous Driving},
  year         = {2025},
  month        = {October},
  url          = {https://github.com/NVlabs/alpasim},
}

@techreport{nvidia2026cosmos3,
  title  = {Cosmos 3: Omnimodal World Models for physical AI},
  author = {{NVIDIA Cosmos Team}},
  year   = {2026},
  url    = {https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf}
}
```

</details>
