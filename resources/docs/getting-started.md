# Getting started

**ALIEN** (**A**rtificial **LI**fe **EN**vironment) is an artificial life simulation that runs on the graphics card. Creatures made of cells grow from genomes, sense their surroundings, move, feed, reproduce and evolve over many generations.

At the first start, a paused welcome scene behind this window demonstrates the physics engine. To view it, press **F1** to hide this documentation and **Alt+B** to close the **Browser**. **Space** runs and pauses the simulation, and **F1** brings this documentation back. Worlds with living and evolving creatures are available in the **Browser**, as described below.

## Open a living world

The **Browser** may cover this window during the following steps, so read them first:

1. Click the **Browser** window to bring it to the front. It is partly hidden behind this window. If it is closed, press **Alt+B**.
2. Select the **Simulations** tab and the **Featured** workspace on the left, if they are not selected yet. Type *Hanging Garden/Base* into the filter field above the pictures.
3. Double-click the picture that remains. ALIEN downloads the world and replaces the current one.
4. Press **Alt+B** to close the **Browser**. This window comes back into view.
5. Press **Space**. Every world opens paused.

In this world, a garden keeps regrowing from rings and ledges, and creatures evolve from a few seed cells to feed on it. If the world runs slowly on your computer, open *Matrix/Base* the same way. It is a much smaller world.

## The way into ALIEN

ALIEN has many settings, and they are easiest to learn with worlds that already work. What you learn there also helps you to judge what an AI agent builds for you. The chapters of **Start here** follow this order:

1. [Watch a living world](watch-a-world.md). Explore a running world, follow a creature and read the statistics.
2. [Play with parameters](play-with-parameters.md). Change the rules of the running world and watch how life reacts.
3. [Work with AI agents](ai-agents.md). Connect an AI agent to ALIEN, describe in plain language what you want and let it build complex worlds and creatures.

After these chapters, you can design worlds and creatures of your own, by hand or with an AI agent. The chapters of **Go further** explain the manual way. [Sandbox and editing](sandbox.md) shows how to draw matter and shape a world, [Your first creature](first-creature.md) builds a creature from its genome, and [Evolution experiments](evolution.md#your-own-experiment-from-scratch) sets up an evolution experiment from scratch.

The buttons at the bottom of each chapter open the previous and the next chapter. The table of contents on the left opens any chapter, also to return after you have followed a link.

> **Note:** An empty world is not a good place to start. **Simulation > New** creates a world without any creatures or matter. Bringing it to life requires creatures that feed and reproduce, an energy supply that they can use and parameters that keep both in balance. That needs much of what this documentation explains. The chapters of **Go further** lead there step by step.

## What ALIEN is

ALIEN is built on a 2D particle engine for soft bodies and fluids that runs entirely on the graphics card. Everything in a simulated world consists of particles. They can be bonded into solid structures, flow as liquids or act as cells with specialized functions such as sensors, muscles and constructors, each controlled by a small neural network. Networks of such cells form creatures that perceive their environment, move, feed, compete and build offspring according to their genome. With mutations enabled, populations evolve and whole ecosystems can emerge. The engine simulates worlds with millions of particles in real time.

![Cells are particles with a neural network, genes and a function. Cells form creatures, and creatures form populations that evolve.](images/particles-to-ecosystems.png)

ALIEN serves three main purposes:

- **Evolution simulations.** Watch how populations adapt, compete and form ecosystems, and run your own experiments. ALIEN is used to study how complexity arises from simple building blocks. After **Start here**, continue with [Evolution experiments](evolution.md).
- **Sandbox game.** Push and throw objects with the mouse while the world runs, as described in [Push the world](watch-a-world.md#push-the-world). The physics engine reacts immediately. Drawing rocks, pouring liquids and cutting objects apart follow in [Sandbox and editing](sandbox.md).
- **Generative art.** Evolution and physics produce a great variety of forms. With colors, glow, force fields and painted backgrounds, ALIEN creates pictures and animated scenes. The Featured worlds in the folder *Artwork* show examples, and [Generative art](generative-art.md) explains how to create your own.

## Finding help

- The documentation has three parts. **Start here** leads into ALIEN. **Go further** explains how life works and how to run evolution experiments, change and design creatures, edit worlds and create art. **Reference** documents every window, cell type, parameter and file format in detail.
- The search field above the table of contents finds any term across all chapters.
- The switch **Show after startup** at the bottom of this window decides whether the documentation opens at the next start.
- [The user interface](user-interface.md) and [Keyboard and mouse](keyboard-and-mouse.md) describe all windows and controls. The [Glossary](glossary.md) explains the terms used in ALIEN.
- [Troubleshooting](troubleshooting.md) helps with common problems, for example when the **Browser** stays empty.
- The community on the [ALIEN Discord server](https://discord.gg/7bjyZdXXQ2) answers questions. The [YouTube channel](https://youtube.com/channel/UCtotfE3yvG0wwAZ4bDfPGYw) has many videos about ALIEN.

Continue with [Watch a living world](watch-a-world.md), which shows how to explore the world that you have opened.
