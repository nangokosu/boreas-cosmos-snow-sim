# Videos

Footage from the [Boreas dataset](https://www.boreas.utias.utoronto.ca/#/boreas) (Burnett et al., 2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified: resized, overlaid, restyled with NVIDIA Cosmos 3, or reconstructed.

Back to the [README](../README.md).

Closed-loop videos show three models in columns (no-snow, sim2real, sim2real + real snow), camera above a top view. Green is the recorded drive, orange the model's plan in the top view, the green box its car, grey boxes other cars, and the faint outline the recorded car. Time 0 is when the model takes over. Times and contacts are from [after_scored_route.txt](../results/closed_loop/after_scored_route.txt), stop durations from [results.csv](../results/closed_loop/results.csv). Far from the recorded path the rendering breaks up (garbled or pink).

Videos with a stopped or braking car use other colours and show no recorded drive, because the human driver never faced that car. There, blue is the model's car and its path, orange its plan, pink the planted car, and light grey the other cars. The collision banner stays on after first contact.

Clip 2 is the earlier one: it ends where clip 1 begins, so the two are one continuous stretch.

## Normal drive

### Clip 1

![Normal drive, clip 1: three models in closed loop](media/closed_clip1_normal.gif)

[Download mp4](media/closed_clip1_normal.mp4?raw=true). Reconstructed scene, one of 10 runs, other cars replay their recorded paths and do not react. In this run, the sim2real + real snow model passes the 4 m limit at 6.6 s (scored route 66.2 m) and later, at 15.1 s, is touched from behind by a replayed car. The no-snow model passes 4 m at 17.6 s, only after its car is beyond the end of the recorded path (reached at 16.8 s), where the distance is measured to a straight extension of that path.

### Clip 2

![Normal drive, clip 2: three models in closed loop](media/closed_clip2_normal.gif)

[Download mp4](media/closed_clip2_normal.mp4?raw=true). Reconstructed scene, one of 10 runs, other cars replay their recorded paths and do not react. The recorded driver also slows to a crawl and stops at this intersection. In this run, the sim2real model first drops below 0.5 m/s at 12.7 s and is still crawling when the run ends. The no-snow model (15.5 s) and the sim2real + real snow model (14.2 s) pass 4 m only after their cars are beyond the end of the recorded path, where the distance is measured to a straight extension of it.

## Stopped car

### Clip 1

![Stopped car, clip 1: three models in closed loop](media/closed_clip1_stopped_car.gif)

[Download mp4](media/closed_clip1_stopped_car.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. All three models hit the stopped car, first 1.0 s after takeover. The simulator keeps running after contact.

### Clip 2

![Stopped car, clip 2: three models in closed loop](media/closed_clip2_stopped_car.gif)

[Download mp4](media/closed_clip2_stopped_car.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. All three models hit the stopped car, first 1.4 to 1.5 s after takeover. The simulator keeps running after contact.

## Braking car

### Clip 1

![Braking car, clip 1: three models in closed loop](media/closed_clip1_braking_car.gif)

[Download mp4](media/closed_clip1_braking_car.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. All three models hit the braking car, first 3.2 to 3.3 s after takeover. The simulator keeps running after contact.

### Clip 2

![Braking car, clip 2: three models in closed loop](media/closed_clip2_braking_car.gif)

[Download mp4](media/closed_clip2_braking_car.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. All three models hit the braking car, first 5.6 to 7.0 s after takeover. The simulator keeps running after contact.

## Slippery road

### Clip 1

![Slippery road, clip 1: three models in closed loop](media/closed_clip1_slippery.gif)

[Download mp4](media/closed_clip1_slippery.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. A grip limit is applied to the car. The sim2real + real snow model passes the 4 m limit at 6.6 s.

### Clip 2

![Slippery road, clip 2: three models in closed loop](media/closed_clip2_slippery.gif)

[Download mp4](media/closed_clip2_slippery.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. A grip limit is applied to the car. The models behave much as in the normal run.

## Stopped car on a slippery road

### Clip 1

![Stopped car on a slippery road, clip 1: three models in closed loop](media/closed_clip1_stopped_car_slippery.gif)

[Download mp4](media/closed_clip1_stopped_car_slippery.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. All three models hit the stopped car. The simulator keeps running after contact.

### Clip 2

![Stopped car on a slippery road, clip 2: three models in closed loop](media/closed_clip2_stopped_car_slippery.gif)

[Download mp4](media/closed_clip2_stopped_car_slippery.mp4?raw=true). Reconstructed scene, one run, other cars replay their recorded paths and do not react. All three models hit the stopped car. The simulator keeps running after contact.

## No other cars

### Clip 1

![No other cars, clip 1: three models in closed loop](media/closed_clip1_no_cars.gif)

[Download mp4](media/closed_clip1_no_cars.mp4?raw=true). Reconstructed scene, one run, all other cars removed. The sim2real + real snow model passes the 4 m limit at 7.1 s.

### Clip 2

![No other cars, clip 2: three models in closed loop](media/closed_clip2_no_cars.gif)

[Download mp4](media/closed_clip2_no_cars.mp4?raw=true). Reconstructed scene, one run, all other cars removed. The no-snow model drops below 0.5 m/s at 10.9 s, before it finishes its scored route at 11.9 s (5.4 s of needless stop), and later moves again. The sim2real model drops below 0.5 m/s at 14.5 s, and the sim2real + real snow model passes 4 m at 16.0 s, after its scored route and after its car is beyond the end of the recorded path.

## Open loop on real snow

![Open loop on real snow](media/open_loop_snow.gif)

[Download mp4](media/open_loop_snow.mp4?raw=true). Plans are drawn on recorded video and never move the car. Dots are 0.5 s apart; the ringed dot is at 2 s. The clip was fixed before scoring.

## Reconstruction against the real camera

![Reconstruction against the real camera](media/reconstruction_vs_real.gif)

[Download mp4](media/reconstruction_vs_real.mp4?raw=true). A validation scene. Time counts from the start of the clip.

## Synthetic snow, curve

![Synthetic snow, curve](media/synthetic_snow_curve.gif)

[Download mp4](media/synthetic_snow_curve.mp4?raw=true). Clear source beside 3 prompts. Prompt-trial clips, not training clips. Note the artefacts.

## Synthetic snow, straight

![Synthetic snow, straight](media/synthetic_snow_straight.gif)

[Download mp4](media/synthetic_snow_straight.mp4?raw=true). Clear source beside 3 prompts. Prompt-trial clips, not training clips. Note the artefacts.
