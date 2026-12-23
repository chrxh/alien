# How life works

In [Watch a living world](watch-a-world.md), you watched creatures in a running world and followed their numbers in the **Statistics** window. This chapter explains the ideas behind what you saw: what cells and creatures are, where their energy comes from, how they sense and act, and how they reproduce, evolve and die. No knowledge beyond the chapters of **Start here** is needed. Keep a world with creatures running while you read, for example *Evolution/Presets/Hanging Garden/Base*, and compare what you read with what you see.

Afterwards, you can tell what the creatures in a world are doing and why a population grows or shrinks. Several parameters from [Play with parameters](play-with-parameters.md) appear again here, so you can see which idea each of them affects. The details are in the reference chapters [Cell types](cell-types.md), [Energy](energy.md) and [Genomes and construction](genomes.md).

## Cells and creatures

A **creature** is a network of **cells**. Like all objects in ALIEN, cells are round particles, but they are alive. Each cell carries energy and has a **cell type** that determines its special ability, for example to sense, to move or to attack. It also runs a small **neural network** that decides what the cell does. Cells are linked by **connections**, which hold the creature together like elastic bonds. Energy and information flow along these connections.

All cells of a creature share the same **genome**, the blueprint from which the creature was built.

![A creature: a sensor, a depot, base cells, muscles and a cell with a constructor that builds new cells from the genome](images/creature-schematic.png)

In this picture, each kind of cell has its own color. In a running world, colors mean something else. With the default **Object coloring**, each cell shows its **customization color**, one of ten colors that the genome assigns to it. Many simulation parameters can be set per color, so cells of different colors can follow different rules. The brightness of a cell shows its energy. To see the cell types, zoom in far and press **Alt+O** for the **Cell info overlay**, as in [What you see](watch-a-world.md#what-you-see).

Besides creatures, a world can contain **solids** such as rocks and walls, **fluids**, **free cells** and **energy particles**. [Materials](sandbox.md#materials) describes all kinds of matter.

## Energy keeps cells alive

Every cell needs energy. Cells hold two kinds of energy:

- **Usable energy** keeps the cell alive and pays for its actions. If it falls below the **Minimum energy**, 50 by default, the cell starts to die. The **Normal energy**, 100 by default, is the typical amount a cell has. Building a new cell costs this amount.
- **Raw energy** is energy that has not been processed yet. Cells collect raw energy when they absorb energy particles or attack other cells. Only **digestor** cells can turn raw energy into usable energy. Raw energy keeps the customization color of its source, so that [digestion rules](cell-types.md#digestion-rules) can set what a creature is able to digest.

**Minimum energy** and **Normal energy** are parameters in the *Cell life cycle* group. Leave **Normal energy** unchanged, because many other values refer to it. Digestors and the other cell types are listed in [The cell types at a glance](#the-cell-types-at-a-glance).

Usable energy flows along the connections between cells, so well-supplied cells feed their neighbors. The energy that a creature spends on building a new cell goes into the new cell.

Energy is recycled. The energy that a cell spends on an attack, an injection or a muscle movement is released again, and so is all energy of a dying cell. Released energy becomes energy particles that other cells can collect, unless a part of it flows back into the external energy pool, as the next section explains. See [Energy](energy.md) for the complete picture.

## Where energy comes from

Each world has its own energy supply, and this supply decides how much life the world can hold. Inside the world, creatures get energy in two ways:

- They absorb **energy particles**. Released energy reappears as energy particles next to the cell that released it or at a **radiation source**, a place where energy particles appear. Radiation sources create fertile places where plant-like creatures can live on the particles.
- They feed on free cells or attack other creatures. This needs **attacker** cells and a digestor directly connected to the attacker, which turns the stolen energy into usable energy.

Many worlds also have an **external energy pool**, a store of energy outside the world. Creatures can draw energy from it to build new cells, and radiation sources can draw energy from it to emit energy particles. The **Backflow** sends a part of all released energy back into the pool. With a backflow, the size of the pool limits how much life the world can carry. The energy in the pool is the **External energy amount**, and both parameters are in the *Guided energy supply* group. Apart from the pool, energy never appears out of nothing, unless you edit the world.

The two ways inside the world form food chains, from creatures that live on energy particles to hunters that prey on other creatures. The **Absorption factor** in the *Radiation* group sets how much energy the cells of each color take from energy particles. The **Food chain color matrix** in the *Cell type: Attacker* group sets which colors can feed on which. In several Featured worlds, the color of a creature therefore shows its role. In *Evolution/Presets/Vortices/Base*, for example, green grazers live on the energy particles of the glowing radiation sources, while red hunters cannot use them and must prey on the grazers. The descriptions of the worlds in the **Browser** use names such as plants, grazers, hunters and prey for these roles. See [Typical setups](energy.md#typical-setups).

## Sense, think, act

Cells act in **cycles** of 6 time steps. A time step is the smallest unit of time in the simulation. In every cycle, each cell does two things:

1. **Think.** The neural network of the cell reads the signals of its connected cells and some information about the cell itself, such as its energy and age. From these inputs, it calculates a new **signal**. It can also keep a few values in its memory for the next cycle.
2. **Act.** The cell type uses the signal. A muscle cell moves when its signal tells it to, a sensor cell writes what it has found into the signal, an attacker cell attacks when it is triggered, and so on.

The connected cells read this signal in the next cycle. In this way information travels through the creature from cell to cell, so a sensor at one end of a creature can steer the muscles at the other end. [The genome is the blueprint](#the-genome-is-the-blueprint) explains in which direction the signals travel.

The signal consists of eight **channels**, numbered #0 to #7. Most cell types use channel #0 as their trigger or strength, and some use further channels, for example #1 for a direction. [Cell types](cell-types.md) lists the meaning of every channel, and [Neural networks and signals](neural-networks.md) explains the networks in detail.

When you zoom in on a running world, cells light up to show channel #0 of their signal and whether they are attacked. See [Watching signals](neural-networks.md#watching-signals).

## The genome is the blueprint

A genome is organized in three levels:

- The **genome** holds a list of **genes** and some general settings, such as the mutation rates.
- A **gene** describes a group of cells and their geometric **shape**, for example a straight segment, a triangle or a hexagon.
- A **node** describes a single cell of a gene: its cell type, its color, its neural network and its angle.

The first gene is the **root gene**. It describes the body of the creature. A node can additionally carry a **constructor**. A cell with a constructor builds the cells of a gene, one after another. This is how creatures grow arms, organs or flowers, and how they build offspring.

![A genome consists of genes, and genes consist of nodes. Constructors refer to the genes they build.](images/genome-structure.png)

A creature that is placed into a world from a genome grows from a **seed**: a single cell whose constructor builds the root gene. When the body is complete, it detaches from the seed and the constructors inside it start to work. Offspring need no seed, because a constructor of the parent builds them directly. [Change a creature](change-a-creature.md) shows how to place a creature from a genome.

The order of the nodes also decides in which direction signals travel. By default, each cell copies the signal of the cell that was built from the next node of its gene. Signals therefore flow from the last node of a gene towards its first node, node 0, against the order in which the cells were built. [The default network](neural-networks.md#the-default-network) explains the details.

![Signals travel from cell to cell. Each cell reads the signal of its neighbor in the next cycle.](images/signal-flow.png)

## Reproduction and evolution

A creature reproduces when one of its constructors builds the root gene again and **separates** the result. The new cells then form an independent creature, the **offspring**, which receives a copy of the genome.

The genome of a creature can **mutate** when the creature starts to build its first offspring. From then on, the creature uses the mutated genome itself and passes it on to all of its offspring. Each genome contains its own **mutation rates**, which determine how likely each kind of change is, for example a different weight in a neural network, a new node, a lost gene or a different cell type. [Mutations](mutations.md) explains the kinds of mutation and their rates.

Most mutations are harmful, some are neutral and a few are beneficial. Creatures with beneficial mutations collect more energy, build more offspring and spread. Over many generations, this leads to evolution.

Evolution is slow. Visible changes in bodies and behavior often need hundreds of thousands to millions of time steps. Not every world evolves. The welcome scene that ALIEN shows at the first start, for example, is not made for evolution. The worlds in *Evolution/Presets* are made for it, and the snapshots in *Evolution/Results* show what emerged in them after long runs. See [Evolution experiments](evolution.md).

Related creatures form a **lineage**. They share a **Lineage id**, which the creature inspection (**Alt+P** in edit mode) shows, see [Follow a creature](watch-a-world.md#follow-a-creature). A creature founds a new lineage when the mutations that it has accumulated within its current lineage exceed the **New lineage threshold** in the *Mutations* group. The **Statistics** window lists the lineages and shows how they grow and shrink. With **Object coloring** set to *Lineage*, each lineage gets a color of its own, see [Change the look](play-with-parameters.md#change-the-look).

## Death

A cell starts to die when:

- its usable energy falls below the **Minimum energy**, for example because it was attacked,
- it exceeds the **Maximum age** of the *Cell life cycle* group, if the world sets one,
- it has lost the connection to the first cell of its creature, the **head cell**, for example because the creature was torn apart,
- it belongs to an offspring that is still under construction and has lost the connection to its constructor, for example because the constructor cell died.

Dying cells disintegrate over time and release their energy, as described in [Energy keeps cells alive](#energy-keeps-cells-alive). The **Decay rate of dying cells** in the *Cell life cycle* group sets how fast.

Death frees energy and space for new creatures, which keeps evolution going. If a population dies out, or grows until the simulation slows down, see [Troubleshooting energy](energy.md#troubleshooting-energy).

## The cell types at a glance

When you zoom in far, the **Cell info overlay** (**Alt+O**) labels each cell with its type.

| Cell type | Ability |
| --- | --- |
| [Base](cell-types.md#base) | No special ability. Only the neural network runs. Used for relaying signals and for the structure of a body. |
| [Depot](cell-types.md#depot) | Stores usable energy and releases it again on demand. |
| [Sensor](cell-types.md#sensor) | Scans the surroundings for energy, solids, free cells or other creatures. |
| [Generator](cell-types.md#generator) | Produces a periodic signal, like a heartbeat. |
| [Attacker](cell-types.md#attacker) | Steals energy from free cells or from cells of other creatures. |
| [Injector](cell-types.md#injector) | Infects foreign cells with its own genome, like a virus. |
| [Muscle](cell-types.md#muscle) | Moves the creature by bending, stretching or pushing. |
| [Defender](cell-types.md#defender) | Protects against attackers or injectors. |
| [Reconnector](cell-types.md#reconnector) | Creates or removes connections to other objects. |
| [Detonator](cell-types.md#detonator) | Explodes after a countdown. |
| [Digestor](cell-types.md#digestor) | Converts raw energy into usable energy. |
| [Memory](cell-types.md#memory) | Delays, records, stores or smooths signals. |
| [Communicator](cell-types.md#communicator) | Exchanges signals with other creatures. |
| [Void](cell-types.md#void) | A temporary placeholder that disappears after construction. |

The ability to construct other cells is not a cell type of its own. Any cell except a void cell can additionally carry a [constructor](cell-types.md#constructor).

You now know the ideas behind a living world. [Evolution experiments](evolution.md) shows how to run and vary evolution with the presets, and [Change a creature](change-a-creature.md) shows how to open and change the genome of a living creature.
