# Adapting a camera-only driving policy to snow with synthetic driving data from NVIDIA Cosmos 3

NVIDIA Cosmos 3 is the world model here: I used Cosmos3-Nano, as released, to turn clear drives into snow, and post-trained a driving model on those clips. The driving model, NVIDIA's Alpamayo 2 Edge, is itself built on Cosmos 3 Edge ([model card](https://huggingface.co/nvidia/Alpamayo2-Edge)). I built the whole loop to test whether that helps on real snow: data, training, open-loop evaluation and closed-loop simulation.

Code and configs are being cleaned up and will be added here; links to them open once they are.

![Closed loop on a reconstructed snow road: three models drive the same scene side by side, camera view above a top view](docs/media/closed_clip1_normal.gif)

[Download mp4](docs/media/closed_clip1_normal.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. The model with 10 % real snow passes the 4 m departure limit 6.6 s after taking over (scored route 66.2 m, [runs](results/closed_loop/results.csv)). The clear-only model also passes 4 m, at 17.6 s, but only after its car is beyond the end of the recorded path (reached at 16.8 s), where the distance is measured to a straight extension of that path ([times](results/closed_loop/after_scored_route.txt)).

Footage from the [Boreas dataset](https://www.boreas.utias.utoronto.ca/#/boreas) (Burnett et al., 2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified: resized, overlaid, restyled with NVIDIA Cosmos 3, or reconstructed.

## TL;DR

- I rendered 269 snow clips from clear drives with NVIDIA Cosmos 3 (Cosmos3-Nano), rejected 73 of them ([labels](data/diagnostics/hood_artifact_review_labels.csv)), and used clips from the remainder to post-train a driving model and choose its checkpoint.
- The Cosmos snow showed no proven gain on real snow: its path error was 0.004 m lower than the clear-only model's, 95 % CI of the gain [-0.001, 0.013] ([results](results/open_loop/results.md)).
- The clear-only model has a lower path error than constant velocity on the snow test, 0.044 m against 0.114 m ([results](results/open_loop/results.md)) (no interval computed).
- This is a carefully designed experiment, run at the scale that limited compute allowed.
- In closed loop all three models hit a car planted in their lane, in every planted-car scenario on both clips ([results](results/closed_loop/table.csv)).
- The evidence is small: one training seed, 3 road pieces in open loop, 2 adjoining clips with one run each in closed loop.

## What I built

| Area | What I did | Code |
|---|---|---|
| Synthetic data from a world model | Turned clear drives into snow with NVIDIA Cosmos 3 (Cosmos3-Nano) | [planning](src/boreas_cosmos_diffusion/synthesize.py), [transfer](src/boreas_cosmos_diffusion/transfer_client.py) |
| Imitation learning | Predict the human driver's next 6.4 s of waypoints from a front camera and past poses | [dataset adapter](src/boreas_cosmos_diffusion/alpamayo_adapter.py) |
| Two-stage post-training of a driving VLA | LoRA on NVIDIA Alpamayo 2 Edge: clear driving first, then snow only | [LoRA](src/boreas_cosmos_diffusion/lora.py), [training loop](src/boreas_cosmos_diffusion/train_loop.py) |
| Data pipeline | Streamed download, labels from poses, road segments, data splits | [data prep](src/boreas_cosmos_diffusion/data_prep.py), [splits](src/boreas_cosmos_diffusion/splits.py) |
| Open-loop evaluation | Path error and pace ratio with paired intervals | [metrics](src/boreas_cosmos_diffusion/metrics.py), [eval](src/boreas_cosmos_diffusion/eval.py) |
| Closed-loop simulation | Rebuilt Boreas drives as AlpaSim scenes and added my own driver | [scene builder](scripts/sim/build_scene.py), [driver](scripts/sim/boreas_edge_driver/) |
| Car detection for simulation | AlpaSim needs the other cars' tracked boxes and has no detector, so I added CenterPoint and a tracker | [detector](scripts/sim/detect_vehicles.py), [tracker](scripts/sim/vehicle_tracks.py) |
| Evaluation rigour | Locked test data, a settings hash check, checks on what each model trained on | [data checks](src/boreas_cosmos_diffusion/training_data_checks.py), [tests](tests/) |

## Question, dataset and experiment design

Can snow made by NVIDIA Cosmos 3 adapt a camera-only driving policy to real snow?

**Dataset.** [Boreas](https://www.boreas.utias.utoronto.ca/#/boreas) ([Burnett et al., 2023](https://arxiv.org/abs/2203.10168)) was recorded in Toronto by driving a repeated route over the course of one year, in sun, rain and snow. Here a drive, or recording, means one trip around that route on one day. So the weather changes while the road stays the same, which makes a clear-to-snow comparison possible. The route is about 8 km long ([segments](configs/segments.yaml)).

The models see one front camera and the past vehicle poses. Poses also give the labels. Lidar is used only to build simulation scenes, never as a model input.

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

A fixed stretch of the route is **held out**: no model trains on it, and a buffer separates it from the **train segment** ([segments](configs/segments.yaml), [code](src/boreas_cosmos_diffusion/segments.py)). It is mostly the same streets driven the other way, so it tests a new direction and viewpoint, not an unseen place. The map shows this: the held-out stretch runs beside the train segment, in the opposite direction.

**Synthetic data.** Cosmos3-Nano turns clips from the 3 source drives into snow, guided by their depth, with one of three pooled prompts per clip ([config](configs/synthetic.yaml)). Clips of the clear validation drive are turned into snow too; those are used only to choose a checkpoint. Each snow clip reuses the trajectory of its clear source, slowed by a factor from published ranges ([trajectory.yaml](configs/trajectory.yaml)). Rejected clips are left out of training ([config](configs/synthetic.yaml)).

```mermaid
flowchart LR
  clear["Clear drives"] --> stage1["Stage 1: clear-only model"]
  source["Other clear drives"] --> cosmos["NVIDIA Cosmos 3: snow transfer"]
  cosmos --> synthetic["Stage 2: Cosmos snow model"]
  stage1 --> synthetic
  stage1 --> real["Stage 2: Cosmos snow plus 10 % real snow"]
  cosmos --> real
  realsnow["Real snow drive"] --> real
  stage1 --> evaluation["Open-loop and closed-loop tests on real snow"]
  synthetic --> evaluation
  real --> evaluation
```

Three models are tested ([config](configs/eval.yaml)):

- **Clear-only:** stage 1, no snow.
- **Cosmos 3 snow:** real snow is used neither to train it nor to choose its checkpoint.
- **Cosmos 3 snow + 10 % real snow:** adds 10 % of the real-snow pool.

The videos label the last two "+ synthetic snow" and "+ synthetic + 10% real snow".

Design safeguards:

- Validation and test use whole held-out drives ([splits](src/boreas_cosmos_diffusion/splits.py)). The exception: the 10 % model trained on the train segment of the snow test drive and is tested on its held-out segment.
- Test data stays locked until every checkpoint is chosen ([eval](src/boreas_cosmos_diffusion/eval.py)).
- The failure rule was written before any test score: the Cosmos snow model must beat the clear-only model, with a 95 % CI of the difference that excludes 0 ([derived metrics](src/boreas_cosmos_diffusion/derived_metrics.py)). Its metric became path error, also before any test score.
- **The snow test drive was changed after the first scores were seen.** The first drive, 2021-02-02-14-07, has a bare road with snow beside it. The new drive, 2021-01-26-11-22, has snow on the road. The rule for its held-out segment alone was fixed after the first scores were seen and before any score on the new drive. The [earlier results](results/open_loop/bare_road_test/results.md) are published.
- Constant velocity is a reference, and the clear-only model is the baseline ([metrics](src/boreas_cosmos_diffusion/metrics.py)).
- Intervals are paired, over pieces of drive rather than frames ([derived metrics](src/boreas_cosmos_diffusion/derived_metrics.py)).

What limited compute allowed: one training seed, one run per closed-loop clip, two clips, and snow doses of 5 % and 10 % in training. Limited data is a separate problem: there are few public snow drives on this road.

## Models and training

The base model is NVIDIA's Alpamayo 2 Edge, a driving vision-language-action model. I train a LoRA adapter of rank 32 on its language model, projector and action head. The base weights stay frozen. Settings are in [train.yaml](configs/train.yaml).

| | Stage 1 | Stage 2 |
|---|---|---|
| Data | Clear drives | Snow only: NVIDIA Cosmos 3 snow, or Cosmos snow plus real |
| Starting weights | Alpamayo 2 Edge | Alpamayo 2 Edge with the stage-1 adapter merged and frozen |
| Steps | 64980 | 17496 |
| Checkpoint chosen on | Clear validation drive | Cosmos snow model: Cosmos snow version of the clear validation drive. 10 % model: real-snow validation drive |

Stage 2 starts from a merged and frozen stage-1 adapter with a new adapter on top. So every snow model starts from the same clear driver.

## Synthetic snow with NVIDIA Cosmos 3

NVIDIA Cosmos3-Nano, used as released, repaints a clear video as snow, guided by its depth to keep the scene layout. Three prompts are pooled ([config](configs/synthetic.yaml)):

1. "Bright daytime, light snowflakes visible near and far, continuous thin white snow covers most of the road, two darker tire tracks, faint lane markings, snow along roadsides."
2. "Bright daytime, fresh snow covers the road; hidden markings, two darker compacted tracks per lane, curbs and low snowbanks define edges; moderate visible flakes fall near and far."
3. "Bright daytime, deep snow covers the entire road; packed, slightly grey tire tracks follow lanes, plowed snowbanks on both edges define its shape; heavy visible flakes fall near and far."

![A clear source clip on a curve beside three Cosmos 3 snow versions of it](docs/media/synthetic_snow_curve.gif)

[Download mp4](docs/media/synthetic_snow_curve.mp4?raw=true). Clear source beside Cosmos snow from the 3 prompts. These are prompt-trial clips, not training clips.

![A clear source clip on a straight road beside three Cosmos 3 snow versions of it](docs/media/synthetic_snow_straight.gif)

[Download mp4](docs/media/synthetic_snow_straight.mp4?raw=true). Prompt-trial clips again. Visible artefacts across these trials include lost lane markings, near-black trees and invented objects.

People drive slower in snow. So the trajectories of Cosmos snow clips are slowed by a factor drawn from published ranges ([trajectory.yaml](configs/trajectory.yaml)), never from Boreas snow data.

269 clips were rendered. 73 were rejected because the generator drew an enlarged car bonnet across the road, or might have ([labels](data/diagnostics/hood_artifact_review_labels.csv)).

## Open-loop results

![Planned paths of the three models drawn on recorded snow video](docs/media/open_loop_snow.gif)

[Download mp4](docs/media/open_loop_snow.mp4?raw=true). Plans are drawn on recorded video and never move the car. Dots are 0.5 s apart; the ringed dot is at 2 s. The clip was fixed before scoring. The three models are clear-only, one trained with NVIDIA Cosmos 3 snow, and one with Cosmos snow plus 10 % real.

- **Path error:** mean distance from the planned points to the path the human drove. Driving slower on the same path costs nothing. Lower is better.
- **Pace ratio:** distance planned along that path divided by the human's. 1.0 is human pace.
- **ADE:** distance to the human's position at the same moment. It penalises slowing down.

Snow test, held-out segment, first 2 s, 305 frames in 3 pieces ([metrics](results/open_loop/metrics.csv), [derived](results/open_loop/derived_metrics.csv)). Gain is the clear-only path error minus the model's, so positive is better.

| Model | Path error (m) | Path error gain over clear-only (m), 95 % CI | Pace ratio | ADE (m) |
|---|---|---|---|---|
| Clear-only | 0.044 | reference | 0.985 | 0.213 |
| Cosmos 3 snow | 0.040 | 0.004 [-0.001, 0.013] | 0.982 | 0.218 |
| Cosmos 3 snow + 10 % real | 0.047 | -0.003 [-0.006, 0.002] | 0.982 | 0.216 |
| Constant velocity | 0.114 | not computed | 0.997 | 0.392 |

The failure rule holds: the Cosmos snow gave no proven gain on the real-snow test, so that model did not beat the clear-only model. With 3 pieces this is not conclusive.

Two validation checks support the basics. On validation snow, constant velocity is worse than the clear-only model by 0.258 m of path error, 95 % CI [0.164, 0.361] ([table](results/open_loop/validation/val_real_snow_table.csv)). On clear validation data, shuffling the images raises path error from 0.068 m to 0.480 m, so the clear-only model uses the camera ([check](results/open_loop/validation/shuffled_check.csv)). The same table does not favour the snow models ([table](results/open_loop/validation/val_real_snow_table.csv)): on validation snow the Cosmos snow model had a higher path error than the clear-only model, by 0.006 m, 95 % CI [0.002, 0.011], and every snow model had a worse ADE. The validation snow drive has snow beside the road, not on it ([tags](data/sequence_weather.csv)).

## Closed-loop results in AlpaSim

A recorded drive becomes a scene in four steps: convert camera, lidar and poses to NVIDIA's NCore format, detect cars in the lidar, reconstruct with NuRec, and run it in AlpaSim with my driver ([guide](docs/CLOSED_LOOP.md)). The car then moves where the model's plan takes it, and the camera image follows.

### Solving a missing piece: finding the other cars

AlpaSim can replay the other cars in a scene, but it has no car detector: it needs each car's tracked box as input. The hand-labelled boxes of Boreas that I found cover a different drive. Without boxes the recorded traffic could not be replayed as cars that a model can hit. So I built the missing step around CenterPoint, a pretrained lidar detector:

- **Adapted it to Boreas.** CenterPoint was trained on nuScenes, which uses a different lidar. I converted the lidar frames and chose the lidar history, intensity scale and score threshold on the labelled drive, without retraining ([detector](scripts/sim/detect_vehicles.py), [settings](configs/closed_loop.yaml)).
- **Turned boxes into cars.** My tracker joins the boxes of each scan into one path per car and checks them against the camera image ([tracker](scripts/sim/vehicle_tracks.py)). AlpaSim then replays these cars.
- **Measured it.** On a separate stretch of the labelled drive, 69 % of its boxes matched a labelled vehicle, and it found 75 % of the labelled vehicles within 54 m, or 95 % of those within 20 m ([scores](results/closed_loop/car_detector_scores.csv)). A match means that the box centres are at most 2 m apart. This is one summer drive without snow, so accuracy in snow is unknown.

### Scenarios and results

The six scenarios reported here: normal drive, stopped car in the lane, braking car ahead, slippery road, stopped car on a slippery road, and no other cars.

![Closed loop second clip: three models on the same reconstructed road](docs/media/closed_clip2_normal.gif)

[Download mp4](docs/media/closed_clip2_normal.mp4?raw=true). Reconstructed scene, one run, other cars replay and do not react. At this intersection the recorded driver also slows to a crawl and stops. The model trained on NVIDIA Cosmos 3 snow slows too: it first drops below 0.5 m/s at 12.7 s and is still crawling when the run ends. The needless-stop score counts 0.1 s ([runs](results/closed_loop/results.csv)). The other two drive on. They pass 4 m only after their cars are beyond the end of the recorded path, where the distance is measured to a straight extension of it ([times](results/closed_loop/after_scored_route.txt)).

![Closed loop with a stopped car in the lane: all three models hit it](docs/media/closed_clip1_stopped_car.gif)

[Download mp4](docs/media/closed_clip1_stopped_car.mp4?raw=true). Reconstructed scene, one run, other cars replay and do not react. A failure: all three models hit the stopped car. The simulator keeps running after contact. First contact comes 1.0 s after takeover on the first clip and 1.4 to 1.5 s on the second ([times](results/closed_loop/after_scored_route.txt)), so this scene may be too hard to separate the models.

![Closed loop with a car ahead that brakes hard: all three models hit it, the clear-only model at the lowest speed](docs/media/closed_clip2_braking_car.gif)

[Download mp4](docs/media/closed_clip2_braking_car.mp4?raw=true). Reconstructed scene, one run, other cars replay and do not react. The car ahead brakes hard, and all three models hit it: the clear-only model 7.0 s after takeover at 1.73 m/s, the Cosmos snow model at 5.6 s and 4.17 m/s, and the 10 % model at 5.9 s and 3.82 m/s ([runs](results/closed_loop/results.csv), [times](results/closed_loop/after_scored_route.txt)). The clear-only model then stays behind the car. The other two drive on through it, because the simulator keeps running after contact.

Mean of 2 clips, one run each ([table](results/closed_loop/table.csv), [report](results/closed_loop/report.md)). Route completed is the share of the scored route driven before the car is more than 4 m from the human's path or has an at-fault collision. The difference is model minus clear-only, so negative is worse. The scored route is only the part of the recorded path that a car at half the human's pace can finish before the run ends ([eval.yaml](configs/eval.yaml)): 66.2 m on the first clip and 47.4 m on the second ([runs](results/closed_loop/results.csv)). Route completed, sideways distance and pace ratio cover only this part; needless stops are counted until the run ends.

| Normal drive | Route completed | Difference, 95 % CI | Left the 4 m limit | Mean sideways (m) | Pace ratio |
|---|---|---|---|---|---|
| Clear-only | 1.000 | reference | 0 of 2 | 0.529 | 1.066 |
| Cosmos 3 snow | 1.000 | 0.000 [0.000, 0.000] | 0 of 2 | 0.863 | 0.946 |
| Cosmos 3 snow + 10 % real | 0.861 | -0.139 [-0.279, 0.000] | 1 of 2 | 0.953 | 1.075 |

The interval of zero width comes from two identical outcomes, not from precision. With 2 clips, the ends of the other interval are simply the two per-clip differences.

The closed-loop failure rule asks whether the Cosmos snow raises route completed. It did not, so the rule holds ([report](results/closed_loop/report.md)). With 2 clips this is not conclusive and is true only on these 2 clips. The clear-only model already scored 1.000 on both, so this test had no room to show a gain.

| Planted-car scenarios, impact speed (m/s) | Clear-only | Cosmos 3 snow | Cosmos 3 snow + 10 % real |
|---|---|---|---|
| Stopped car | 5.92 | 6.20 | 6.20 |
| Braking car | 4.16 | 5.46 | 5.40 |
| Stopped car, slippery road | 5.01 | 5.76 | 5.60 |

What closed loop added, on these 2 clips:

- The 10 % model, with a 2 s open-loop path error of 0.047 m on this drive, went more than 4 m from the human's path on the first clip. This is one run on rendered images, so the renderer may play a part.
- None of the three models avoided the planted car.
- A model can wait longer than the recorded driver. With no other cars on the second clip, the clear-only model dropped below 0.5 m/s at 10.9 s, where the recorded driver was crawling, and 5.4 s count as needless stop ([runs](results/closed_loop/results.csv), [times](results/closed_loop/after_scored_route.txt)). This is one run.

The slippery road changes a run only when a model asks for more braking or steering than the grip allows.

All videos are in the [gallery](docs/VIDEOS.md).

| Scenario | Clip 1 | Clip 2 |
|---|---|---|
| Normal | [video](docs/VIDEOS.md#normal-drive) | [video](docs/VIDEOS.md#normal-drive) |
| Stopped car | [video](docs/VIDEOS.md#stopped-car) | [video](docs/VIDEOS.md#stopped-car) |
| Braking car | [video](docs/VIDEOS.md#braking-car) | [video](docs/VIDEOS.md#braking-car) |
| Slippery road | [video](docs/VIDEOS.md#slippery-road) | [video](docs/VIDEOS.md#slippery-road) |
| Stopped car, slippery road | [video](docs/VIDEOS.md#stopped-car-on-a-slippery-road) | [video](docs/VIDEOS.md#stopped-car-on-a-slippery-road) |
| No other cars | [video](docs/VIDEOS.md#no-other-cars) | [video](docs/VIDEOS.md#no-other-cars) |

## What went wrong and what I learned

- **The data loader invalidated four models.** It filtered by recording instead of by episode, so the first four models trained on NVIDIA Cosmos 3 snow used the wrong rows. I retrained all four. Training now compares the loaded rows of every arm before it starts ([checks](src/boreas_cosmos_diffusion/training_data_checks.py), [test](tests/test_training_data_contract.py)).
- **The generator drew bonnets.** I scanned and reviewed every synthetic clip for this artefact and rejected the affected ones ([scan](scripts/hood_artifact_scan.py)). The clips were not screened for other artefacts.
- **One scene could not be reconstructed.** It failed with a NaN error in 3 attempts. I replaced that clip.
- **One random seed was reused at every step.** It appeared to cause most needless stops on validation clips. The driver now changes the seed at each step. Some stops remain.
- **A metric was removed after the results were seen.** "Gap closed" was undefined in every test cell. No score or verdict changed.

## Limitations

- There is one training seed, so seed-to-seed variation is unknown.
- The open-loop snow test has 3 pieces of one drive.
- The closed-loop test has 2 adjoining clips of one continuous stretch, with one run each.
- One clip replaced another whose scene would not build; it was picked by position only, after the first clip's scores were seen.
- The snow test drive was changed after the first scores were seen; on the [first drive](results/open_loop/bare_road_test/results.md) both models trained with NVIDIA Cosmos 3 snow (one also with 10 % real snow) had a worse ADE than the clear-only model, with no proven path gain.
- The held-out segment is mostly the same streets driven the other way.
- The 10 % model trained on snow from the same day and recording as the snow test.
- The two snow models also differ in how their checkpoint was chosen.
- There is no synthetic-clear control. The generator is Cosmos3-Nano and the driving model is built on Cosmos 3 Edge, the same model family, so the effect of snow cannot be separated from the effect of the generator.
- No test checks whether the snow models lost clear-weather driving.
- Other cars in simulation replay their recorded paths and do not react.
- The other cars come from a detector, so some may be missing or false.
- Rendered views break up far from the recorded path.

## Next steps

The pipeline and the design are in place; the main thing missing is compute. In each list, the step that would remove the most uncertainty comes first.

**With more compute, using the existing code:**

1. Train more seeds.
2. Run more and longer closed-loop clips, with repeated runs.
3. Train the larger real-snow doses (25, 50, 100 %) already defined in [experiments.yaml](configs/experiments.yaml).
4. Add a synthetic-clear control with NVIDIA Cosmos 3, to separate the effect of snow from the effect of the generator.
5. Repeat the study for rain.

**Needs new data or design:**

1. Collect more snow-covered drives, with more curves.
2. Check that each planted-car scene can be solved at all.
3. Add recovery and braking data.

## Reproduce

```bash
git clone https://github.com/nangokosu/boreas-comsos-snow-sim.git
cd boreas-comsos-snow-sim
uv venv -p python3.11 && uv sync --extra dev
```

Training, synthesis with NVIDIA Cosmos 3 and simulation need Linux x86_64 with an NVIDIA GPU. A training smoke run peaked at 19465 MiB of GPU memory ([note](configs/train.yaml)).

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
