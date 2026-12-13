---
kicker: CS 180 final project · Computer vision
title: Chess-bot: a modified SO-101 that plays chess
dek: We are a group at Berkeley that came together out of an initial passion for VLAs that set out to make a robot arm play chess. This is an engineering postmortem on our efforts to do so.
authors: **Jack Tianxi Yang**, Andrew Boldi, Dianyuan Zou, Nathan Jimenez, Manni Cui
affiliation: University of California, Berkeley · December 2026
---

<!-- This file is the whole write-up. Edit, save, refresh. Cheat sheet at the bottom. -->

## Introduction

Making a robot play chess involves reading the position, choosing a move, then picking and placing a piece without disturbing other pieces. I'll mainly detail how we handled perception and manipulation, since we used Stockfish for chess intelligence.

Kripner and Straka used the same arm, an SO-101, to play full games against a person. A small network reads the board from an overhead camera, Stockfish picks the move, and a fine-tuned π0.5 vision-language-action model (VLA) does the pick and the place while scripted inverse kinematics (IK) handles everything else. Their board sits at one fixed, measured pose.

Our vision was a robot that plays simul-chess: one arm sliding along a rail past several boards. Our first idea was to detect each board before every move, aim the IK at the detected squares, and keep the VLA for the close-range pick and place, so that a board placed anywhere would need no new demonstrations. We made three pivots along the way, each from something we observed:

1. **The arm was too short.** The stock SO-101 reaches every square only on boards with squares of about 30 mm. We designed a longer arm, verified it in simulation and with finite elements, and printed it. [A longer arm ↓](#arm)
2. **The learned policy didn't work in closed loop.** Neither of our two π0.5 fine-tunes completed a single move in simulation. We moved manipulation to a planner with IK and collision checks. [The policy ↓](#vla)
3. **Open-loop IK wasn't accurate enough.** Sag, backlash and calibration error put the printed arm's gripper 5 to 20 mm from where its model said, and the error grew with elbow extension. [The wrist loop ↓](#wrist)

So instead of learning pick and place from demonstrations, we measure the gripper against the board through a wrist camera and make millimetre corrections on the way down. A chessboard is a flat grid of known size, which is exactly what people print out to calibrate cameras. The target is already in the scene.

This is a systems project and a case study, not a new method. In the end it's Gambit's 2011 approach, visual servoing from a camera on the hand, on hardware that costs two orders of magnitude less.

{{ timeline }}

## The system

![Three camera views of the chessboard at one instant: from the side, from overhead, and from the wrist with a queen held in the gripper.](media/three_cameras.jpg "One instant of the game of 8 December, from the side camera, the overhead camera, and the wrist camera with a queen in the jaws.") {wide}

The long arm is clamped to a table beside a 15-inch folding wooden board with 42 mm squares and an ordinary wooden set. It sits on Black's side. Three cameras watch: an overhead Logitech C920, a side camera, and a global-shutter camera on the wrist.

The person plays White by hand. A board service reads the fixed cameras every few seconds. When it confirms a legal move, Stockfish (limited to Elo 1500, one second per move) picks the reply. A MuJoCo twin of the rig plans the big motion, with collision checks of the arm, jaws, camera housing and carried piece against every other piece. Over the square, the wrist camera takes over. Afterwards the board is read again to check the move, and a failed move is retried.

None of it works without calibration: each lens from a ChArUco board, joint offsets fitted from touches, the fixed cameras by PnP on the board's 49 inner corners, and a board model taught with the arm powered. We learned that last one the hard way: a board taught with the arm limp put powered moves about 17 mm off and 30 mm high.

## Finding the board

Our original plan rested on one claim: if the robot can find a board that has moved, it can aim at it. The detector looks for the board's inner corners, scores each hypothesis by whether light and dark squares alternate around the 49 inner corners, and refines a board-to-image homography with RANSAC. When pieces hide the outer ranks it falls back to sub-grids. The same homography rectifies the board, so each square can be read on its own.

{{ board }}

To test the claim, we shifted and rotated the board in Kripner and Straka's released simulator and aimed a scripted arm from three sources.

| Arm aims from | random poses | unmoved | moved grid |
|---|---:|---:|---:|
| The board's fixed, nominal pose | 0% | 80% | 0% |
| **The detected pose** | **80%** | **80%** | **79%** |
| The true pose | 78% | 80% | 82% |

*King-move success in simulation with a scripted arm on boards moved by up to ±40 mm and ±15° (40 random poses, 20 unmoved moves, 180 moves on a grid of poses). Aiming at the detected pose recovers the unmoved success rate. The remaining failures belong to the scripted pick itself.*

The detected board's centre was a median 0.7 mm from the truth. Aiming from a detected pose works. Whether a VLA survives the hand-off is a separate question, and we never got to test it.

## The policy that never moved a piece {#vla}

We fine-tuned π0.5 on 300 scripted king moves from the simulator, on one rented GPU for about ten hours (the original work used eight GPUs). Offline it looked fine: the fingertip error over a 50-action chunk fell from 90.0 to 32.6 mm. In closed loop it scored `0 / 30`. The arm travelled to the king, knocked it over or hovered, and went home without closing the jaw. The scripted expert scored 8 of 8 in the same grader, so it wasn't the harness.

A retrain for the long arm, on 520 new demonstrations, also scored `0 / 30`. Afterwards we found that its pieces had been scaled 1.84×, which gave a 116 mm king.

We don't claim π0.5 can't do this task. We claim we didn't get it to with a fraction of the original compute, and that offline error didn't predict closed-loop failure. No π0.5 policy ever ran on our real arm.

## Reading moves, not pieces

We spent two weeks on reading arbitrary positions from photos. The best model, a DINOv2 ViT-S trained on ChessReD plus 11,625 validated frames from online chess videos, reads 99.1% of squares on held-out videos. But steep overhead views, exactly what a robot's fixed camera sees, stayed weak. On the original robot's overhead frames it called the king a bishop 56% of the time. On the first evening with the long arm, a YOLO piece detector found nothing at all in the room's evening light.

The conclusion shaped the final system, and Kripner had already reached it: in a game, the robot doesn't need to recognise pieces. It knows the position. It only needs to see which squares changed, and the rules name the move. On a 32-piece start position this got all 32 squares and colours right, while the detector's own type labels were mostly wrong.

{{ reader }}

## A longer arm {#arm}

Tournament boards have 57 mm squares and a border the base can't stand on. We set a bar we called "all green": on every one of the 64 squares, the gripper must grasp both a pawn and a king at no more than 15° of tilt, carry a pawn over the tallest piece, and reach a tray beside the board. We swept the two link extensions in 5 mm steps and kept only pairs that stayed all green with the base 10 mm off and the board yawed by 1°. We chose +140 mm on the upper arm and +150 mm on the forearm.

![Render of the stock arm and the longer arm stretched out side by side.](media/arm_stock_vs_long.jpg) ![Render of the long arm reaching across a tournament-size chessboard.](media/arm_over_board.jpg "The stock and long follower, stretched (horizontal reach 513 and 803 mm), and the long arm over a 57 mm board. Both are renders from our CAD and simulator.")

{{ reach }}

Longer links mean more torque at the shoulder: at the far corner, 82% of the servo's stall torque. A spring behind the shoulder brings the simulated peak from 2.87 to 1.63 N·m. Finite-element analysis put the printed PLA at 3–5 MPa against a 45 MPa strength. The weak points were elsewhere: the spring's mounting ear, which we gusseted, and tipping, since a free-standing base lifts in every load case. A paper budget for gear backlash predicted up to 13 mm at the gripper. That warning turned out to be right. The arm prints in about 12 hours from 340 g of PLA.

The printed arm exposed what the models had missed. The spring bowed and popped below a shoulder angle we had assumed safe. At the stock gains the elbow lagged 2–6°, which is 20–50 mm at the gripper. We tried having the arm set up the board from 32 pieces on the table, and by 3 a.m. it had placed four.

## The wrist loop {#wrist}

This is the core of the project. Over a square, the wrist camera sees the board's inner corners. From them we solve for the camera's pose relative to the board, and so for where the gripper really is, without using the arm's kinematic model at all. A keypoint detector, PiecePose, gives each piece's base and top in the same frame. The loop descends in a few looks, moving the tool a few millimetres each time, closes the jaw without moving the arm's goals, lifts, carries, and does the same over the target square.

{{ wrist }}

The first night on the real arm, with one pawn, gave 4 clean pick-and-places in 17 attempts, with the code changing between attempts. The real arm needed things simulation hadn't: a single gripper orientation per pick, a jaw that closes without re-sending arm goals (otherwise the arm sank 8–10 mm), and a droop model for the first look. The piece detector, trained on whole-board views, found the pawn in only 3 of 14 close wrist views. So we rendered synthetic wrist views of this exact set, pasted in the real jaws, and retrained it.

Later that night, over 16 pawn moves, the jaw closed 14 times and held 14 times. In 13 placements the pawn ended a mean 2.6 mm (at most 5.0 mm) from the square's centre, by the loop's own look after release.

## The games

The first real play, on 21 November, used the stock arm on a small board and was stopped while castling, because the wrist camera's housing (which the twin didn't model) pressed into the arm's own shoulder.

On 8 December the long arm played Black against the first author:

```
1. e4 e6 2. d4 d5 3. e5 b6 4. Nf3 Bb7 5. c4 Bb4+ 6. Nc3 c5 7. Bg5 Qc8 8. Bd3 dxc4 9. Bxc4 Ne7 10. Bxe7 Kxe7 11. O-O cxd4 12. Qxd4 Rd8 13. Qh4+ Kd7 14. Rad1+ (paused)
```

It wasn't a clean game. We logged five hardware incidents (among them three cameras overrunning one USB controller, and two losses of servo power) and fifteen arm-move incidents, and some moves were finished by hand. The rank next to the robot's base was the worst: most moves there are outside what the loop can do, and the open-loop fallback missed the king in 4 of 4 grasps.

{{ timing }}

On 10 December, after a new calibration procedure and fixes from the incident list, the robot played two games as Black. In the first it delivered checkmate with its queen on h2 on move 11. The second ran to move 20 before the person ended it.

> We want to state the compromises plainly. Each game spanned several program launches. We switched off two height floors after one blocked the mating move by 1.6 mm, let the loop continue on its own estimate when no board pose was measured, lowered the margin needed to confirm a move, allowed up to ten retries, and adjusted one camera's exposure by hand. We report no per-move statistics for these games.

## What we learned

**The hard part was knowing where the gripper is.** We expected it to be the learned policy. The arm's model was 5–8 mm off from kinematics and hand-eye calibration, plus 3–17 mm from droop and servo error, against a grasp that tolerates about 2 mm. No offline calibration closed that gap on a printed arm with hobby servos. Measuring against the board did. It's the lesson Gambit drew in 2011: the close-range stage has to see what it is doing.

**Two routes to the same game.** Kripner's system learns the close-range stage, from teleoperated demonstrations (they release 1,014 real episodes) and a π0.5 served from a remote GPU. Ours measures it, with no demonstrations and an ordinary wooden set, and pays for that with calibration, a planning twin and a great deal of engineering.

**Simulation was right about geometry and wrong about contact.** The twin's reach, torque, collision and tipping predictions held up. Jaw angles at grasp, sag under load, the spring near its slack length, and anything we didn't model, like a camera housing or a USB cable, it got wrong.

**The VLA question is still open.** Whether a VLA needs no new data once it is aimed at a detected board remains untested. The pieces to test it now exist: Kripner's released demonstrations, and an IK player that completes moves on its own and could generate more on any board pose.

## Limitations

The headline result is two games on one board, one set and one rig, with relaunches, relaxed safety limits and no per-move statistics. It shows the system can play, not how reliably. The loop's placement numbers come from its own camera and were checked only by eye and ruler. The rank nearest the base is still hard. The arm was designed for 57 mm squares, but every real game used smaller boards, so that claim is verified in simulation only. Much of the code was written with AI coding agents under our direction, and we kept a results log in which each experiment's design was written down before its numbers. The [paper](chessbot-paper.pdf) has all of it.

---

**Team.** Jack Tianxi Yang, Andrew Boldi, Dianyuan Zou, Nathan Jimenez, Manni Cui. Built for CS 180 / 280A (Intro to Computer Vision and Computational Photography) at UC Berkeley, Fall 2026.

The project started from the SO-101 chess robot of Kripner and Straka, whose simulator and data we used early on. Code and run records: [github.com/flhkl1/chess-bot](https://github.com/flhkl1/chess-bot).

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
