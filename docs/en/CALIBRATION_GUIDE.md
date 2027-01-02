# How to tune the driving of a small car (calibration know-how)

Created: 2026-12-31. A procedure for fixing, by measurement, a small car that does not go straight, does not turn, or does not travel a consistent distance.

- **Chapters 1–7 can be used for other cars.** They assume a car pushed by its rear wheels and steered by the direction of its front wheels (RC-type cars, educational robots). For a car that turns only by the speed difference between left and right wheels, skip the parts about steering
- **Chapter 8 holds values for PiCar-X only.** Do not copy them to another car
- The procedure was written from experience with one PiCar-X. It has not been tried on another car
- **To look for a cause from a symptom**, use “Machine & calibration” in the Control Center or `uv run python -m src.e2e.calibration.causes`. The knowledge is in `python/configs/causes.toml`, with the machine on which each item was confirmed
- Screen names are given as they appear in English. The screens open in Japanese at first; switch them with the button at the bottom left of the Control Center or at the top right of the launcher

## 1. What matters most

1. **Fix the mechanics first and the software second.** A software correction can hide dragging or wheel slip but cannot cure it. Once the mechanics are fixed, the hidden correction becomes an error in the opposite direction
2. **When a correction stops working, suspect the mechanics instead of adding more.** On PiCar-X, a correction that had removed the drift stopped working five days later. The cause was not the value but a dragging front wheel
3. **Change one thing at a time, and compare before and after with the same measurement.**
4. **One to three good runs are not a pass.** Occasional faults stay invisible until you increase the number of runs (chapter 6)
5. **After a mechanical repair, measure every value again.** Distance, speed and the steering center all change

## 2. Order of tuning

If an earlier step is off, the values from later steps mean nothing. Work from the top.

| Order | What to tune | Why it comes first |
|---|---|---|
| 1 | Wheel rotation, play, wiring | It affects everything else |
| 2 | Whether both drive wheels can push | If one cannot push, neither steering nor output balance works |
| 3 | The steering center | It is hard to tell from a left-right output difference, so settle it by eye first |
| 4 | The left-right output difference | Corrects only what remains after the steering center is right |
| 5 | Inner and outer output when turning | After straight driving is right |
| 6 | The lowest output that moves the car | Sets "one step" and the lower limit for slowing down |
| 7 | The length of one step, speed, turning speed | Last. Measure again after changing any of 1–6 |

## 3. Mechanical inspection

### 3.1 Switch off the power and check by hand

1. **Flick each non-driven wheel with a finger and compare how long the left and right take to stop.** If only one stops early, that one is dragging. This was the cheapest and most effective check
2. **Move the wheel along its axle and look for a little play.** With no play, the wheel is squeezed between washers or plates
3. Tilt the car and spin the wheels to see whether the tilt changes how they turn. If it does, something is touching
4. Set the steering to 0 and look from above to see whether the front wheels point straight ahead
5. Look for dirt, hair, worn tires and loose wires

Before repairing, **read the official assembly drawing for that car first**. How a wheel is held differs even between cars from the same company (screw, bearing, plastic rivet).

### 3.2 Turn one drive wheel at a time

Give output to the left only, then the right only, for a short move forward, and see whether the car moves.

| Result | What it may mean |
|---|---|
| Both sides move the car | The drive wheels can push. Any remaining error is the steering center or the left-right difference |
| Only one side fails | That drive wheel slips, is lifted, or has a wiring fault. **Or it loses to another wheel that is dragging** |
| Fails forward but works backward | Something catches only when pushing forward |
| Sometimes moves, sometimes not | The drag and the pushing force are almost balanced |

**Pitfall**: "the left drive wheel alone does not move the car" does not mean "the left drive wheel is bad". On PiCar-X it failed 11 times in a row and the left rear wheel was suspected, but after the left **front** wheel was repaired, the same rear wheel moved the car a long way. When the car does not move, look at what drags as well as at what pushes.

## 4. Tuning the steering and the output

### 4.1 Steering center

1. Decide by eye the value at which the front wheels look straight at steering 0
2. Drive straight briefly and measure whether the car drifts right or left (five runs or more)
3. Change the value a little at a time (3° steps on PiCar-X) and find where the drift changes direction
4. If the correction grows large (10° or more as a guide), or the front wheels look angled to the eye, do not hide it with steering; go back to chapter 3
5. Compare straight runs after returning to 0 from full right and from full left. A difference means play in the steering

### 4.2 Left-right output difference

Use this only when the car still drifts the same way with the steering center right. Slow down the faster side.

- Change it a little and see whether the turning speed changes. **If a large change barely affects the turning speed, the left-right difference is not the cause** (on PiCar-X, 0, 10 and 20% all gave the same result)
- The useful range is small. If a large difference is needed, go back to chapter 3

### 4.3 Inner and outer wheels when turning

Decide how much to slow the inner drive wheel or speed up the outer one when steering.

```
inner = output × (1 − |steering angle| / 100 × inner slowdown / 100)
outer = output × (1 + |steering angle| / 100 × outer boost / 100)     both capped at 100%
```

- Slowing the inner wheel too much takes it below the "lowest output that moves the car" in 4.4, and the car stops before it turns
- An extreme split can temporarily make up for a mechanical fault. **It is useful as a test to identify the cause, but not as an everyday setting**

### 4.4 The lowest output that moves the car

Below a certain output the motors do not turn. Near that output, **the same command sometimes moves the car and sometimes does not**.

1. From standstill, raise the output by 5 at a time and find the value that always moves the car
2. Lower the output while driving and note the value at which it does not stop (lower than from standstill)
3. Keep the output you normally use above that value, and make sure neither wheel drops below it when turning

## 5. Length of one step, and speed

Use this when you want something like "one press of the button is about 5 cm".

1. Fix the output at the "lowest output that moves the car" and **change only the time**
2. Choose about three times, move forward and backward five times each, and compare the medians
3. Choose the time closest to the target. **Distance is not proportional to time.** There is a delay before the car moves and it slides a little after the command ends, so measure rather than calculate
4. Measure speed over a section that excludes the start. Do not work it back from a short move

Turning speed and the "effective wheelbase" are used for maps and for monitoring motion.

```
effective wheelbase = speed × tan(steering angle) ÷ turning speed (rad/s)
```

It includes tire slip and the inner-outer output difference, so it does not match the length measured with a ruler. It also changes with the steering angle, so measure at the angle you normally use.

## 6. Measuring, and its pitfalls

### 6.1 What to measure with

| Method | Good for | Not usable when |
|---|---|---|
| Comparing still images before and after a move | Small heading changes (up to about 15°) | The car turned a lot, or nearby objects fill the image |
| Consecutive images while driving | Turning speed, and whether the car turned suddenly partway | Plain walls, dark places, fast turns |
| The forward ultrasonic sensor | Distance and speed of a straight run | The car is at an angle, cloth or thin legs, too far away |
| Eyes and a ruler | Checking the three above | ― |

With a gyro, measure the heading with the gyro rather than images. One was fitted to PiCar-X on 2027-01-01. In straight runs toward a plain white wall, the image estimate was off by up to 9°, while the gyro agreed within about 2° with a check against still photos (§10.2 of E2E_SPECIFICATION).

### 6.2 Before trusting a measurement

- **Always look at the share of images that could be judged.** Do not use the heading from a run where it is below 60%. A "0.0°" once meant "not a single image could be measured", not "straight"
- **Before measuring, place the car where it can see patterns or objects.** Going back and forth shifts the position little by little, and measurements stop working partway
- The ultrasonic sensor suddenly returns absurd values. Take several separate readings, use the median, and drop runs that jump too far from the previous value
- Record the battery voltage, the floor and the date. All of them affect driving
- Floor brightness varies by about a factor of two within the same room. Do not decide "where the car is" or "whether it is on a table" from the floor value alone

### 6.3 How many times to measure

The chance of missing a fault that happens once in seven runs:

| Runs | Chance that it never happens and is missed |
|---|---|
| 3 | About 63% |
| 10 | About 21% |
| 20 | About 5% |

Judge straight driving on at least 10 runs, 20 if possible. Write down not only the average but also **how many runs were outside the limit**.

### 6.4 Measuring safely

- Give drive commands a short expiry so that the car stops by itself when the connection drops
- **Measure on the floor. Do not drive on a table.** Before driving, ask a person whether the car is on the floor
- Do not switch off drop detection. After moving to another place, take the floor baseline again. Dark cables and black rugs cannot be told from a drop
- A car with no rear sensor should go back only as far as it went forward
- Going back and forth changes the heading a little each time, even with the same steering on the way back. This car shifted by about 55° after six turning round trips, and objects came in front even during straight runs. Check the surroundings with the camera or otherwise every one or two round trips
- Soft things such as cloth and bedding reflect ultrasound poorly, and thin legs may not show up until the last moment. Before measuring, swing the camera left and right and also look toward where the car will turn
- Even a flat surface, seen at an angle, may not show up on the ultrasonic sensor or may keep reading farther than it is. When measuring the stopping distance, first stop about 50 cm short of the surface and measure; try the safety stop only once you know the distance is short enough. Also have a mechanism that stops the car by calculation, from the last reliable distance and the distance traveled, in case the surface is lost. With a steeply angled wall, the sensor may keep reading something beyond the wall, and that calculation cannot be trusted either. **Face the surface almost squarely, and look around every time**
- If the distance ahead suddenly shrinks, stop measuring and look around. Even when the safety stop works, the car may overshoot and hit something
- Leave out any run where the car may have hit something, even if the result looks good. Signs are image motion approaching 0 during a command, and the turning speed dropping sharply at the end
- Make trial settings last only for that session and do not change the saved settings. Save once decided, and keep a copy of the previous settings

## 7. Keeping records

Record not only the values but **the state of the car they were measured on**. Treat driving data and calibration from before a mechanical repair as belonging to a different car.

| What to record | Example |
|---|---|
| Date, floor, battery voltage | |
| Mechanical state (what was repaired, number of parts) | |
| Steering center, left-right output difference, inner-outer split | |
| Lowest output that moves the car | |
| Output and time of one step, distance traveled (forward, backward) | |
| Speed, turning speed (right, left), and the steering angle used | |
| Number of straight runs, and how many were outside the limit | |
| What has not been checked yet | |

## 8. PiCar-X values (do not use on other cars)

### 8.1 Front wheels

Each front wheel turns on a single plastic rivet (R30185), with washers B on the inner side. Step 26 of the [official assembly drawing](https://raw.githubusercontent.com/sunfounder/sf-pdf/master/assembly_file/z0104v33-a0001013-picar-x.pdf) shows three on each side. On this car there was no play and the left front wheel dragged, so one was removed on each side (2026-12-31).

### 8.2 Current settings, and before and after the repair

| Item | Before | After (2026-12-31) |
|---|---|---|
| Steering center `DIR_SERVO_OFFSET` | 6 | 0 |
| Left-right output difference `MOTOR_BALANCE` | 0 | 0 |
| Inner slowdown `TURN_INNER_SLOWDOWN`, outer boost `TURN_OUTER_BOOST` | 100, 0 | 100, 0 |
| Lowest output that moves the car (`MIN_MOVING_SPEED`) | 40 | 40 (not measured again) |
| 0.4 s at output 40 | About 0.7 cm | About 12 cm |
| Speed at output 50 | 11.3 cm/s (November) | About 21 cm/s (median of 29 runs, battery 7.4–7.8 V) |
| One step of ▲▼ | Output 40, 0.4 s | Output 40, 0.25 s (forward 5.8–6.8 cm, backward 3.5–6.2 cm) |

### 8.3 Remaining problems

- **Within ±3° over 3 seconds straight (the M6 completion criterion) was met in 6 of 8 runs.** The others were −3.8° and −4.2° (night of 2026-12-31, battery about 8.1 V). At 1.5–2.5 seconds, all 15 runs were within ±2.6°
- Runs that turned right at about 10–20° per second, seen in 3 of 21 runs at midday the same day, did not appear in the 23 runs that night. The cause is unknown
- There is play in the steering. Returning to 0 from the right gives 0 to +2.0° to the right, and returning from the left gives −0.8 to −2.6° to the left (1.5 s, four runs each). This does not explain the large turns
- For steering 30° to the right, few images could be read, so the value is only a reference
- In straight runs of about 60 cm measured by self-calibration on 2027-01-02, 4 of 10 were outside ±3° (average 2.3° to the right, up to 6.0°). The same command gives a different result each time, so a steering correction does not fix it (§4.6.5 of E2E_SPECIFICATION)

The values derived from speed and turning are `speed_cm_s_per_unit = 0.42` and `wheelbase_cm = 12.5` in `configs/motion.toml`. The earlier values are kept in `[[map.before]]`, and maps of runs from before the repair are drawn with them.

### 8.4 Tools

Run all of these in `python/`. `run`, `wheel_check` and `speed_check` move the car.

| What you want to know | Command |
|---|---|
| Whether both rear wheels can push | `uv run python -m src.e2e.wheel_check --i-understand-the-car-will-move` (“Rear wheel check” in the launcher) |
| Whether the car goes straight | `uv run python -m src.e2e.m3_check run --scenario forward --seconds 3 --i-understand-the-car-will-move` |
| How steering relates to turning | `uv run python -m src.e2e.m3_check steering` (only reads logs) |
| The lowest output that moves the car | `uv run python -m src.e2e.speed_check --i-understand-the-car-will-move` |
| Recording the state of the car as a version | `uv run python -m src.e2e.registry.body add --id <version> --title <title> --set dir_servo_offset=0` |

The background and detailed measurements are in §4.6 and §9.3 of [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md).
