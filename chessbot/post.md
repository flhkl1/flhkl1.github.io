---
kicker: CS 180 final project · Computer vision
title: Chess-bot: a modified SO-101 that plays chess
dek: We are a group at Berkeley that came together out of an initial passion for VLAs that set out to make a robot arm play chess. This is an engineering postmortem on our efforts to do so.
authors: **Jack Tianxi Yang**, Andrew Boldi, Dianyuan Zou, Nathan Jimenez, Manni Cui
affiliation: University of California, Berkeley · December 2026
---

<!-- This file is the whole write-up. Edit, save, refresh. Cheat sheet at the bottom. -->

## Introduction

In my final semester at Berkeley I was captivated by exploring intelligence in the world of atoms. VLAs seem to be a leading approach taken by many leading companies, and I personally believe (as I argue in [my Unbox Robotics thesis](https://www.jack-yang.com/writing/unbox-robotics-thesis)) that the ability to rapidly scale up deployment of these systems towards any given task will be what separates good robotics companies from great ones. 

Seeing as Professor Efros wanted a project that was cool which involved Computervision techniques, I thought to kill two birds with one stone and complete a project that explored a mix of VLAs and traditional CV techniques in an interesting way. At the same time I had built an SO-101 and was experimenting with training ACT policies via teleop. 

Through some brainstorming sessions at Caffe Strada, Andrew, Manni, Dianyuan, Nathan and I converged on the idea to make my robot play chess. We surveyed existing literature and saw that Kripner and Straka, PhD students in Prague, had used the same arm to play full games against a person. They use a small CNN to read the board, and then they stream moves to Stockfish. IK then navigates to some neighbourhood above the piece and a fine-tuned VLA (π0.5) does the picking and placing. 

We made two observations here: first of all that the split between using IK to move to the general area and using VLAs to complete more fine-grained manipulation was very clean, and we wanted to co-opt this general idea of dividing labour according to complexity.

The second observation was that Kripner's demo was very impressive but it was one fixed board. Andrew comes from a chess background and introduced our team to simul-chess, where a grandmaster walks around different boards and plays multiple games at once, often beating them all. This felt like a very interesting vision to pursue not only because of what we saw as a cool factor but also because it seemed to involve solving very real engineering problems such as latency and accuracy over long horizon manipulation. 

<!-- PHOTO CREDIT NEEDED: add the source of simul_carlsen.jpg to the caption below. -->
![Magnus Carlsen walking between two long rows of chessboards during a simultaneous exhibition.](media/simul_carlsen.jpg) ![Two yellow robot arms on either side of a chessboard in our simulator, replaying a full game.](media/sim_two_arms_game.gif "Left: Magnus Carlsen playing a simul, one person against a whole room of boards. Right: our MuJoCo simulator with two of our long arms replaying AlphaZero vs. Stockfish 8 (2017) move by move with the wrist-camera loop. A render, not real footage; the overlay notes the held piece's pose is read from the simulator.")

With this long-term goal in mind, our first idea was to basically conduct some small variation on a replication study of Kripner. We would detect the board with disjoint piece and square detection modules, compute homographies to map onto a static board model, script an IK planner at the detected squares, and keep the VLA for the close-range pick and place, so that a board placed anywhere would need no new demonstrations. We made three pivots along the way, each from something we observed:

1. **The arm was too short.** Even on really small 30mm chessboards, the stock SO-101 from Hugging Face struggled to make back rank moves. We posited that this was because at long extension angles for the elbow, the entire system would experience significant downwards force that for some reason our 12V motors weren't equipped to handle. We even ordered a few replacement Feetech servos yet the same issue persisted. We eventually resolved to design a longer arm, verified it in simulation and with finite elements, and 3D printed it. We also bolted on a custom-fit spring as a counterweight to the shoulder joint at long extension angles. [A longer arm ↓](#arm)
2. **The learned policy didn't work in closed loop.** Neither of our two π0.5 fine-tunes completed a single move in simulation. This was sort of the death of our going the Kripner angle. We moved manipulation to a planner with IK and collision checks. [The policy ↓](#vla)
3. **Open-loop IK wasn't accurate enough.** I sort of glossed over the idea of downwards force, but formally: sag, backlash and calibration error put the printed arm's gripper 5 to 20 mm from where its model said, and this error grew with elbow extension. Our first idea was to model this as a hardware deviation function that mapped joint angles to expected deviation and feed this into our IK planner at runtime but due to time constraints we kept only a simple droop model, as a starting guess, and opted for a better approach inspired by numerical methods of optimization. More below. [The wrist loop ↓](#wrist)

As we were grappling with a slow and inaccurate open-loop IK approach, Yuan proposed a key idea: since we have a gripper camera that can perceive at a much higher resolution and at much closer distance, we could use that information to make iterative adjustments for picking and placing. We called this a closed-loop approach.

{{ timeline }}

## The setup

![Three camera views of the chessboard at one instant: from the side, from overhead, and from the wrist with a queen held in the gripper.](media/three_cameras.jpg "One instant of the game of 8 December, from the side camera, the overhead camera, and the wrist camera with a queen in the jaws.") {wide}

We clamp the long arm to a surface beside our 15-inch folding wooden board with 42 mm squares and an ordinary wooden set. The arm plays as Black. We mount three cameras watch: an overhead Logitech C920, a side camera, and a global-shutter camera on the wrist, generally arbitrary as long as the board is in-frame.

The human plays white. A board service module reads what the cameras stream into it every few seconds, and when it confirms a legal move, Stockfish (which we cap to ELO 1500) picks the reply. A MuJoCo twin of the rig plans the big motion in-sim, with collision checks of the arm, jaws, camera housing and carried piece against every other piece. Once this big motion happens the robot gripper arm is hovering over the piece. The wrist camera and closed-loop system will now take over. Afterwards the board is read again to check the move, and a failed move is retried.

One detail that I just glossed over is the notion that we seem to be arbitrarily putting cameras in different positions and the system just seems to work. This isn't true; we have a calibration procedure. First, we calibrate camera intrinsics, specifically each lens from a ChArUco board, then the actual robot - joint offsets fitted from touches, the fixed cameras by PnP on one ChArUco snapshot that both can see, and a board model taught with the arm powered. We learned that last one the hard way: a board taught with the arm limp put powered moves about 17 mm off and 30 mm high. 

{{ frames }}

{{ lens }}

{{ pnp }}

{{ handeye }}

{{ colour }}

## Finding the board

We engineered a detector to be used by the robot to find a board that was moved. It finds the board's 49 inner corners as saddle points in the image, where four squares meet, links them into a lattice, checks that light and dark squares alternate around them, and fits a homography with RANSAC, so it still works when pieces hide much of the board. On the wrist camera, where glare, blur and the jaws break this hand-made test, a small network built on a YOLO backbone finds the corners instead.

{{ board }}

{{ saddle }}

{{ lattice }}

{{ ransac }}

{{ parity }}

{{ rectify }}

{{ heatmap }}

{{ classify }}

{{ reader }}

To check this was enough to aim an arm, we moved the board around in Kripner and Straka's simulator and pointed a scripted arm at it three ways:

| Arm aims from | random poses | unmoved | moved grid |
|---|---:|---:|---:|
| The board's fixed, nominal pose | 0% | 80% | 0% |
| **The detected pose** | **80%** | **80%** | **79%** |
| The true pose | 78% | 80% | 82% |

*King-move success in simulation, boards shifted up to 40 mm and turned up to 20°. The remaining failures are the scripted pick itself.*

Aiming at the detected pose basically recovers the unmoved success rate (median error 0.7 mm). 

## Initial Attempts at using a VLA {#vla}

We fine-tuned π0.5 on 300 king moves we generated with Kripner's simulator and scripted expert, on one rented GPU for about ten hours (Kripner used eight). Offline it looked fine: fingertip error fell from 90.0 to 32.6 mm. In closed-loop simulation it scored `0 / 30`, travelling to the king, knocking it over or hovering, and mostly going home without closing the jaw (it gripped the king once). A retrain for the long arm also scored `0 / 30`.

I don't think this says π0.5 can't do the task, just that we couldn't get it there on a fraction of the compute, and that offline error told us nothing about closed-loop behaviour. No π0.5 policy ever ran on the real arm, and more crucially we didn't feel as if we had the time to go the VLA route before the project deadline. 

## A longer arm {#arm}

Tournament boards have 57 mm squares. We set a bar we called "all green": on all 64 squares the gripper has to grasp a pawn and a king at no more than 15° of tilt and carry a pawn over the tallest piece. Sweeping both link extensions in 5 mm steps, we lengthened the upper arm by 140 mm and the forearm by 150 mm, taking horizontal reach from 513 to 803 mm.

![Render of the stock arm and the longer arm stretched out side by side.](media/arm_stock_vs_long.jpg) ![Render of the long arm reaching across a tournament-size chessboard.](media/arm_over_board.jpg "The stock and long follower, stretched (horizontal reach 513 and 803 mm), and the long arm over a 57 mm board. Both are renders from our CAD and simulator.")

{{ reach }}

The first obvious issue here was shoulder torque: in simulation the peak reached 2.87 N·m, nearly the servo's 2.94 N·m stall. We placed a spring behind the shoulder that brought that peak down to 1.63 N·m. The printed arm (12 hours, 340 g of PLA) still surprised us: the spring popped below an angle we'd assumed was safe, and at stock gains the elbow lagged 2–6°, which is 20–50 mm at the gripper. We also tried having it set up the board from 32 pieces on the table; by 3 a.m. it had placed four.

## The closed-loop {#wrist}

This was the core change that saved this project. The basic idea is that instead of having to model everything via an open-loop planner, we get into some neighbourhood of the piece via a crude approximation and then use the gripper camera to make iterative adjustments until we reach an acceptable state, then we execute a gripping maneuver.

Concretely, once the gripper hovers over a square, the wrist camera sees the board's inner corners. From those we solve for the camera's pose relative to the board, which tells us where the gripper actually is without trusting the arm's model at all. A keypoint detector, PiecePose, finds the piece in the same frame. The loop descends in a few looks, nudging the tool a few millimetres each time, then grasps, carries, and repeats over the target square. We found this to be significantly more reliable for grasping wherever the wrist camera could see the board.

{{ wrist }}

{{ piecepose }}

{{ servo }}

{{ fewcorners }}

{{ fusion }}

The first night that we employed this closed-loop on the real arm, we only got 4 clean pick-and-places out of 17. The first issue we fixed was our piece detector, which was trained on whole-board views and only found the pawn in 3 of 12 close-up wrist views and named it correctly in 1 of 12. Shrinking the detector's input from 1280 to 800 pixels fixed the finding (12 of 12). To fix the naming we rendered synthetic wrist views of our exact set, pasted in the real jaws, and retrained it, after which it named the pawn correctly in 25 of 25 held-out looks. Later that night the jaw closed on 14 of 16 pawn moves and held all 14, with pawns landing a mean 2.6 mm from the square's centre over 13 placements, as measured by the wrist camera's own look.

{{ scale }}

{{ synth }}

{{ jawmask }}

## The games

Our first real game, on 21 November, used the stock arm and got stopped mid-castle when the wrist camera's housing pressed into the arm's own shoulder. On 8 December the long arm played Black against me:

```
1. e4 e6 2. d4 d5 3. e5 b6 4. Nf3 Bb7 5. c4 Bb4+ 6. Nc3 c5 7. Bg5 Qc8 8. Bd3 dxc4 9. Bxc4 Ne7 10. Bxe7 Kxe7 11. O-O cxd4 12. Qxd4 Rd8 13. Qh4+ Kd7 14. Rad1+ (paused)
```

This was a very ugly run. We had five hardware incidents, fifteen arm-move incidents, and some moves finished by hand. The rank next to the robot's base was the worst: nine of the fifteen arm-move incidents were moves from it, because the loop can't find a way to hold most pieces there, so those moves fell back to open-loop planning. That fallback missed the king all 4 times it tried, twice on e8 and twice on d7.

{{ timing }}

On 10 December, after a new calibration procedure and a round of fixes, the robot played two more games. In the first it checkmated on move 11. The second ran to move 20.

> To be upfront: each game spanned way longer than a normal chess game would, across several program launches that each resumed from the position reached. We relaxed safety limits along the way (we switched off two height floors after one blocked the mating move by 1.6 mm, and lowered the margin for confirming a move), allowed up to ten retries, and adjusted a camera's exposure by hand. 

## What we learned

**The hard part was knowing where the gripper is.** The arm's model was off by 5 to 20 mm against a grasp that tolerates about 2 mm, and none of the offline calibration methods we employed closed that gap. Measuring the gripper against the board at every step did.

**The exact nature of the sim-2-real gap in this regime:** Our digital twin got reach and torque roughly right, and got sag, jaw height and the arm colliding with itself wrong. 

**The VLA question is still open.** We never tested whether a VLA aimed at a detected board needs no new data, but the pieces to test it now exist. We can also, with a successful policy now and with some trajectory smoothing, use this working policy to collect data to train our VLA. It is slow and still needs supervision, but in principle we now have a way to generate real demonstrations.

## Limitations

Two games on one board and one rig show the system can play, not how reliably. Placement numbers come from the loop's own camera. 

8th rank is still difficult for the closed-loop planner, and the 57 mm design is only verified in simulation, since every real game was on a smaller board.

Much of the code was written with AI coding agents under our direction. 

The [paper](chessbot-paper.pdf) has the rest.

---

**Team.** Jack Tianxi Yang, Andrew Boldi, Dianyuan Zou, Nathan Jimenez, Manni Cui. Built for CS 180 / 280A (Intro to Computer Vision and Computational Photography) at UC Berkeley, Fall 2026.

Thanks to Kripner and Straka, whose SO-101 chess robot, simulator and data we started from. Code and run records: [github.com/flhkl1/chess-bot](https://github.com/flhkl1/chess-bot).

<!--
CHEAT SHEET (this comment never shows on the page)

  ## Heading              a section;  ## Heading {#name}  also makes it linkable as #name
  **bold**  *italic*  `0 / 30` (monospace numbers)  [text](link)
  1. 2. 3.                numbered list (drawn as circled numbers)
  > text                  a callout box
  | a | b |               a table; an *italic paragraph* right after it becomes its caption
  ```  ...  ```           a monospace block (used for the game's moves)
  ![alt](media/x.jpg "caption")             a figure
  ![a](x.jpg) ![b](y.jpg "caption")         two images side by side, one caption
  ![alt](x.jpg "caption") {wide}            a figure wider than the text column
  {{ board }}             an interactive figure, on its own line. The six are
                          timeline, board, reader, reach, wrist, timing
                          (their code lives in figures/; you shouldn't need to touch it)
  ---                     a thin rule; paragraphs after it are set small, as credits

The title, dek and authors are the block at the very top of this file. The stream and the
paper / Twitch / Code buttons are in index.html (search for data-twitch-video).
-->
