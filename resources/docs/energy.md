# Energy

Cells need energy to exist, to act and to build offspring. How much energy a world holds and how it circulates decides how much life the world can carry. This chapter explains where energy comes from, where it goes and which parameters control it. Most of these parameters are in the groups *Guided energy supply*, *Radiation* and *Cell life cycle* of the **Simulation parameters** window (**Alt+4**).

To see energy at work in a running world first, try the experiments in [Change the energy supply](play-with-parameters.md#change-the-energy-supply).

![The flow of energy through the world and the external energy pool](images/energy-flow.png)

## Forms of energy

| Form | Where it is |
| --- | --- |
| Usable energy | In every cell. It keeps the cell alive and pays for its actions. |
| Raw energy | In cells, separately for each customization color. Unprocessed energy from absorbed particles and attacks, which digestor cells convert into usable energy. |
| Byproduct energy | In digestor cells. Energy that [digestion rules](cell-types.md#digestion-rules) leave over, until the digestor releases it as a free cell. |
| Energy reserve | In constructor cells, shown as **Reserved energy** in the inspection window. Energy set aside for construction, filled for example by the external energy pool. |
| Stored energy | In depot cells, shown as **Stored usable energy**. |
| Object energy | In solids, fluids and free cells, shown as **Energy**. It determines their brightness. Free cells are organic matter without a genome, and their energy is also food for creatures. |
| Energy particles | Free energy that drifts through the world. |
| External energy | In the external energy pool outside the world, if used. |

The energy inside the world is conserved. It changes its form, but the simulation never creates or destroys it, with two exceptions. The external energy pool can supply energy to the world and take energy back. Seeds created with **Create seed with energy** build their first creature without energy cost, which adds new energy to the world. You also change the amount of energy yourself when you edit the world, for example when you create or delete objects. The **Total energy** card of the [Statistics](user-interface.md#statistics) window (**Alt+3**) shows the internal energy, the external energy and their sum.

## How cells gain energy

- **Absorbing energy particles.** When an energy particle hits a cell or a free cell, the object absorbs the fraction of the particle's energy given by the **Absorption factor**, which is 1 by default. A cell adds the absorbed energy to its raw energy in the color of the particle, while a free cell adds it to its object energy. Static cells and static free cells do not absorb energy particles, with the exception of static digestors. Cells that are still under construction do not absorb them either. Fluids let energy particles pass, while connected solids reflect them.
- **Attacking.** Attacker cells steal energy from other cells and free cells. The stolen energy also becomes raw energy, in the color of the target.
- **Digesting.** Digestor cells convert raw energy into usable energy. Raw energy flows from every cell into directly connected digestors. [Digestion rules](cell-types.md#digestion-rules) can restrict which colors of raw energy a digestor converts.
- **Sharing.** Usable energy flows along connections between cells, from the cell with more energy to the cell with less. A cell that is not constructing passes its surplus above the normal energy on to a connected cell that is constructing. A constructing cell with at least the normal energy gives energy only to other constructing cells.
- **External inflow.** Constructors that lack energy can receive energy from the external energy pool.

## How cells lose energy

- **Construction.** Every new cell costs the **Normal energy**, 100 by default. This energy is not released. It moves into the new cell.
- **Actions.** Attacks, injections and muscle movements can cost energy, as set in the parameter groups of the cell types.
- **Being attacked.** Attacker cells of other creatures steal energy from a cell. They take the stored energy of a depot first, then the energy reserve of a constructor and finally the usable energy.
- **Byproducts.** A digestor that applies a digestion rule with an efficiency below 1 keeps the rest of the converted energy as byproduct energy and releases it as a free cell, see [Byproducts](cell-types.md#byproducts).
- **Radiation.** Cells and free cells can emit energy continuously. *Radiation type I* lets them emit a fraction of their energy per time step once they are older than a minimum age. *Radiation type II* lets them emit a fraction of their energy per time step as long as this energy is above a threshold. Usable and raw energy are compared with the threshold separately. Both are off by default. This radiation of cells is not the same as [radiation sources](#radiation-sources), the places where energy particles appear.
- **Death.** A cell starts dying when its usable energy falls below the **Minimum energy**, 50 by default. It also starts dying when it is older than the **Maximum age**, which is infinite by default. Dying cells disintegrate with the probability per time step given by the **Decay rate of dying cells** and release all their energy.

## Where released energy goes

Whenever energy is released, for example through action costs, radiation or the death of a cell, it goes through two steps:

1. If the **Backflow** of the cell's customization color is greater than zero, that fraction of the energy flows back into the external energy pool, as long as the pool holds less than the **Backflow limit**.
2. The rest becomes an energy particle. The **Relative strength** of the base parameters gives the share of particles that are created right next to the cell. The other particles are created at one of the **radiation sources**, chosen according to their relative strengths.

## Energy particles

- Energy particles fly in a straight line until they are absorbed or bounce off connected solids. Inside a layer with a [force field](simulation-parameters.md#force-field), the field also bends their path.
- Particles that come close to each other merge into one larger particle.
- A particle with more energy than the **Minimum split energy** splits into two after a while.
- If **Energy to cell free transformation** is enabled, a particle turns into a free cell as soon as its energy reaches the normal energy.
- Free cells disintegrate into energy particles again when their age exceeds the **Maximum free cell age**. If their energy is below the minimum energy, they disintegrate with the probability per time step given by the **Decay rate of dying cells**, 0.001 by default.

## Radiation sources

A radiation source is a place where energy particles appear. Sources are added with **Add radiation source** in the **Simulation parameters** window. Each source has a position, an optional velocity, a circular or rectangular shape and an optional **Radiation angle** that makes all its particles fly in one direction.

A source receives energy in two ways:

- A share of all energy released in the world, given by its **Relative strength**. The relative strengths of all sources and of the base add up to 1.
- Energy from the external energy pool. In each time step, a source receives the **Inflow for sources** of each color multiplied by its **Relative strength**. With the default inflow of 100 for each of the ten colors, a source with a relative strength of 0.5 draws 500 energy units per time step from a filled pool.

A new source takes the same fraction of the relative strength from the base and from every source that is not pinned. In a world without sources, it gets half, so half of the released energy then appears at the new source instead of next to the cells. The revert buttons do not undo this. Deleting a source gives its share to the base. The thumbtack button next to a **Relative strength** pins it, so that it keeps its value when other sources are added or changed. The **Strength** column of the **Overview** shows the relative strengths of the base and of all sources.

Radiation sources create fertile places where plant-like creatures can live on the particles. Combined with the radiation of cells, they keep energy circulating.

With hardware ray tracing, a source also shines from its area. The light is only drawn and carries no energy. Creatures live on the energy particles of a source, not on its light. Its **Light color**, **Light brightness** and **Light range** set the color of the light, its brightness and how far it reaches. The objects around it cast shadows, which appear as columns of light and shadow. Its **Shadow strength** sets how much of the light the objects block. See [Generative art](generative-art.md#ray-tracing).

## Spawning points

A spawning point is a place marked by a circle that builds creatures again and again at its position. It takes the energy for its creatures from the external energy pool, so it builds no creatures while the pool is empty, which is the default. It is created in the genome editor with **Create spawning point**. In edit mode, it can be selected and moved like other objects, and **Alt+S** opens its inspection window. With a **Velocity** set in its inspection window, it moves through the world, and its seed moves along and pulls the creature under construction. A spawning point holds a list of genomes and builds each creature from a randomly chosen genome of this list. In the mode **Fixed**, only the user changes the list in the inspection window. In the mode **Collecting**, the spawning point also adds a genome at every **Genome uptake interval** of the simulation parameters: the genome of a randomly chosen creature whose genome has no other colors than those of its color filter. In this mode, **Max genomes** limits the length of the list. When the list is full, a new genome replaces the oldest one. Each genome in the list keeps a generation, which is the generation of the creature it was taken from or 0 for a genome added in the editor, and the creatures built from it count their generations on from there. The **Customization color** of a spawning point is set under its properties in the inspection window and also colors the circle that marks it in the world, whose radius is set under its appearance.

The energy for a creature comes from the external energy pool. When the **Spawn interval** has passed and the previous creature has been released, the spawning point places a seed without energy. Like a constructor cell, the seed receives energy from the pool, at most the **Inflow for spawning points** of the spawning point's color in each cycle. It starts building only when it has collected the energy for all cells of the creature. **Concatenations** sets how often the gene is built in a row before the creature is released. The seed disappears afterwards and returns its remaining energy to the pool. With infinite concatenations, the seed only collects the energy of one repetition before it starts, then receives the energy for each further cell in the same way, and the creature grows until it gets separated. A spawning point therefore uses no energy of the world, only the energy of the pool that its creatures consist of.

Without **Separation**, the spawning point keeps a static constructor cell at its position, and a single creature grows attached to it like a plant on its root. The constructor cell receives the energy for each new cell from the pool in the same way as a seed. If the creature gets separated, for example because a cell was eaten, it builds a new creature from a randomly chosen genome of the list. The constructor cell disappears together with its spawning point and is placed again when it is missing. If **Separation** is switched off while a seed is building, the seed becomes this constructor cell and its creature stays attached. With and without **Separation**, **Build interval** sets the number of time steps between two cells of a creature.

## The external energy pool

The *Guided energy supply* parameter group controls an energy pool outside the world. The pool is empty by default, so constructors, radiation sources and spawning points receive nothing from it until you set an **External energy amount** or a **Backflow**. The default values of all these parameters are listed in [Guided energy supply](simulation-parameters.md#guided-energy-supply).

| Parameter | Meaning |
| --- | --- |
| External energy amount | The energy in the pool. It can be infinite. |
| Inflow for constructors | The maximum energy a constructor cell receives from the pool per construction attempt when it lacks energy. If the pool cannot satisfy all requests, the energy is distributed proportionally. |
| Inflow threshold factor | The fraction of the required energy that a constructor must have by itself before it may request energy from the pool. |
| Inflow only for first offspring | Only constructors that have not produced an offspring yet receive energy, and in each creature only the first of them that requests it. Constructors that build parts of their own creature are not restricted. |
| Inflow for spawning points | The maximum energy the seed of a spawning point receives from the pool per cycle when it lacks energy. Constructor cells and seeds share the pool proportionally if it cannot satisfy all requests. |
| Inflow for sources | The energy per time step and color from which the inflow of the radiation sources is calculated. Each source receives this amount multiplied by its **Relative strength**, so the sources together receive less than this amount as long as the relative strength of the base is above 0. |
| Backflow | The fraction of released energy that flows back into the pool. |
| Backflow limit | Backflow stops while the pool holds more than this amount. |

As long as the **External energy amount** is finite, energy only moves between the world and the pool, so the total of internal and external energy stays constant. With a backflow, released energy also returns to the pool, and you can control the amount of life in the world through the size of the pool.

## Typical setups

Featured worlds show the first two setups at work. Open one of them and look at its energy parameters before you build a setup of your own.

**Closed cycle for evolution.** Fill the external energy pool, give constructors an inflow, set a backflow of 0.5 to 1 and a finite maximum age for cells. Old cells die, their energy returns to the pool, and new offspring can be built from it. The population settles at a level that depends on the size of the pool. *Evolution/Presets/Hanging Garden/Base* works this way.

**Radiation-driven ecosystem.** Radiation sources emit energy particles, either with the released energy that their **Relative strength** directs to them or with energy that **Inflow for sources** draws from the external energy pool. Plant-like creatures with many digestor cells absorb the particles, herbivores attack the plants and predators attack the herbivores. In *Evolution/Presets/Vortices/Base*, green grazers live on the particles of the radiation sources, while red hunters prey on them.

**Free energy for art.** Seeds created with **Create seed with energy** in the genome editor build their first creature without energy cost. For decorative scenes, no energy supply is needed at all, as long as the creatures do not reproduce.

## Troubleshooting energy

The simulation parameters named here are in the **Simulation parameters** window (**Alt+4**). The revert button next to a parameter restores its [reference value](simulation-parameters.md#the-parameter-window), usually the value at the time the world was opened.

- **The population explodes and the simulation slows down.** There is too much energy in the world. Lower the **External energy amount**, the **Inflow for constructors** or the **Inflow for sources**. You can also set a finite **Maximum age** or raise **Radiation type I: Strength**, so that cells lose their energy over time. Adding radiation sources does not remove energy, because they only change where released energy appears or bring more energy from the pool.
- **Creatures do not build anything.** Their constructors lack energy. Check the **External energy amount**, **Inflow for constructors** and **Inflow threshold factor**, or give the creatures a way to collect energy.
- **Everything dies after a while.** Energy leaks out of the creatures faster than they can collect it. Check action costs and radiation, and make sure that released energy can be used again, for example through backflow or radiation sources.
- **Attackers gain nothing.** First check the *Cell type: Attacker* group. An entry of 0 in the **Food chain color matrix** means that the color of the attacker gains nothing from the color of its target. **Same lineage protection** and **Size protection** reduce the stolen energy, and an attacker does not attack if its **Energy cost** would bring its usable energy below the **Minimum energy**. If the **Digestion rules** of the *Cell type: Digestor* group contain a rule for the color of the digestors, they only convert raw energy of the input colors of their rules. For creatures that you design yourself, also check the genome: every attacker needs a directly connected digestor cell, and it only attacks when a signal in channel #0 triggers it. In *Creature* mode, it only attacks creatures that a sensor of its own creature has detected in the same cycle. This sensor must work in *Detect creature* mode with **Tag for attackers** enabled. See [Attacker](cell-types.md#attacker).
