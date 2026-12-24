# Evolution experiments

Evolution needs three ingredients: creatures that **replicate**, offspring that **vary** because of mutations, and **selection**, which arises because resources are limited and not every creature can survive. ALIEN provides all three. As the experimenter, you choose the conditions and observe what happens.

The first sections need no prior knowledge. They show prepared worlds in which evolution is already running, what to watch in them and how to vary them. The sections on the three ingredients and on the environment explain what drives evolution. Near the end, a recipe builds an experiment from an empty world, which needs the most knowledge.

![An evolved world after a long run: creatures that nobody designed](images/evolution.jpg)

## Start with a preset

The quickest way to see evolution is a preset. The presets are prepared worlds in the folder *Evolution/Presets* of the **Featured** workspace in the **Browser**. Their creatures already reproduce and mutate, so you only have to run them. The folder *Evolution/Results* holds snapshots of the same experiments after long runs, so you can see what may emerge. [Choose a world](watch-a-world.md#choose-a-world) explains how to open them.

| Preset in *Evolution/Presets* | What it shows | Results in *Evolution/Results* |
| --- | --- | --- |
| *Hanging Garden/Base* | Evolution under gravity and wind. Creatures evolve from a few seed cells and feed on a garden that keeps regrowing. | *Hanging Garden/Snapshot2* after 134 million time steps: hook-shaped worms hunt in the nutrient fluid and crawl along the ledges. |
| *Hanging Garden/Variations/Barrier* | Like *Base*, but a wall splits the garden in two, so two populations can evolve apart. | *Hanging Garden/Snapshot1* after 17 million time steps: swarms of small spider-like creatures roam the garden. |
| *Hanging Garden/Variations/Predator* | Like *Base*, but with a garden across the whole world and a lime-green predator species that can only hunt the evolving creatures. | *Hanging Garden/Snapshot3* after 78 million time steps: many prey have evolved defender cells as armor. *Hanging Garden/Snapshot4* shows this variation in double width and needs a high-end graphics card. |
| *Matrix/Base* | Thin walls split the world into 100 chambers, and every chamber can take its own evolutionary path. It has the fewest objects of all presets. | *Matrix/Snapshot1* after 45 million time steps: each chamber is dominated by its own lineage. |
| *Vortices/Base* | Green grazers live on the energy particles of radiation sources, while red hunters cannot absorb them and must prey on the grazers. | *Vortices/Snapshot1* and *Vortices/Snapshot2* after 19 and 38 million time steps: the hunters change from antler-like to compact honeycomb bodies. |
| *Hydrothermal Vents/Base* | Seven vents feed a deep sea world. Grazers and purple predators evolve among glowing filament plants. | *Hydrothermal Vents/Snapshot1* and *Hydrothermal Vents/Snapshot2* |

In *Swarming/Base*, creatures with a short sensor range pass the positions of prey on to each other and hunt in packs.

Evolution takes time. Changes in bodies and behavior often appear only after hundreds of thousands or millions of time steps, and most results in the table come from runs of many millions. [Let it run](watch-a-world.md#let-it-run) shows how long that takes on your computer and how to keep a world running. To see the difference in a short time, open a preset and its result one after the other.

## Watching evolution

The **Statistics** window (**Alt+3**) is introduced in [Watch the population](watch-a-world.md#watch-the-population). For evolution, these parts of it matter most:

- **Lineages.** A lineage is a family of related creatures. A creature founds a new lineage when its genome has changed enough through mutations since its lineage began. The **New lineage threshold** parameter (*Mutations* group) sets how much change is enough. The **Lineages** card counts the lineages, and the table below the cards lists them. Click a column header to sort the table by it, for example **Creatures** to list the largest lineages first. Watch whether new lineages spread or vanish again.
- **Curves of a lineage.** Click a lineage in the table to show its own curve in the plots. Hold **Ctrl** while you click to compare several lineages. To return to the curve of all lineages, click the row **All filtered** at the top of the table. A lineage whose **Creatures** curve rises while the curves of the others fall reproduces more successfully under the current conditions. This is selection at work, see [Ingredient 3: Selection](#ingredient-3-selection).
- **Body forms** is the number of different bodies in the population. Creatures share a body form if their genomes describe a similar body size, similar limbs, a similar number of muscles and the same colors. A form only counts if at least 10 creatures share it. The curve rises when the creatures become more diverse and falls when they become more alike.
- **Avg generation** is the average generation of the creatures. It rises as new generations replace the old ones.
- **Avg nodes** is the average number of nodes in the genomes. A node describes one cell. A rising value indicates that the genomes become more complex.
- **Avg mutation rate** is the average of the mutation probabilities in the genomes. In the presets, these probabilities evolve as well, so the curve shows how they change. **Mutations /1K** shows how much the genomes change per 1,000 time steps.
- **Genome of a lineage.** The button with the DNA icon at the right edge of the **Creatures** column opens the genome of the creature with the highest generation in the lineage. The **Phenotype** tab of the genome editor previews its body, so you can compare lineages without reading their genomes. See [Open the genome of a creature](change-a-creature.md#open-the-genome-of-a-creature).

To see the lineages in the world, open **Simulation parameters** (**Alt+4**) if it is not open, select **Base** in the **Overview**, type *coloring* into the filter field and click the arrow buttons of **Object coloring** until it shows only *Lineage*. Do not stop at *Lineage + Customization*, which only shifts the colors slightly, or at a list such as *Lineage, Customization*, which means that not all colors have the same setting. With *Lineage*, each lineage gets its own color, matching the dot in front of it in the table. This changes only the picture. See [Change the look](play-with-parameters.md#change-the-look).

## Varying a preset

The easiest experiment of your own starts from a preset. Change one condition and compare how the world develops with and without the change. [Play with parameters](play-with-parameters.md) shows how to change parameters safely and how to undo changes. Read it first.

1. Open the preset. ALIEN creates a flashback of it automatically.
2. Run it unchanged for a fixed number of time steps, for example 500,000. **Total time steps** in the **Temporal control** window (**Alt+1**) counts them, so note its value when you start. ALIEN does not stop by itself, so press **Space** to pause the world when **Total time steps** has risen by that number. Then note the values that interest you in the **Statistics** window, for example the numbers of creatures and lineages and **Avg nodes**.
3. Save the world with **Ctrl+S** under a name of its own, for example *Control*. **Load flashback** in the next step also removes the curves of this run from the **Statistics** window, but the saved world keeps them.
4. Click **Load flashback** in the **Temporal control** window. The world returns to the moment you opened it. If ALIEN was closed in between, the flashback holds the state of the last start instead, so open the preset again from the **Browser**.
5. Change one condition.
6. Run the world for the same number of time steps and compare the values.

Mutations happen by chance, so two runs of the same world can develop differently. A difference means more if it appears again when you repeat both runs. The number of creatures reacts within thousands of time steps. Changes in the creatures themselves need hundreds of thousands to millions.

These conditions matter most for evolution:

- **Energy supply.** Halve or double the **External energy amount** (*Guided energy supply* group). This works in *Hanging Garden/Base* and its variations, where a large part of the energy that cells release flows back into the pool (**Backflow**). The size of the pool only matters once the pool runs low, see [External energy amount](play-with-parameters.md#external-energy-amount). In *Vortices/Base*, the energy circulates through the radiation sources, so the pool hardly matters there. Watch whether the number of creatures follows and whether other lineages win when energy is scarce. New lineages get new numbers in every run. Compare the runs by the bodies of their largest lineages, with the DNA button and the **Phenotype** tab, or by **Avg cells** and **Avg nodes**, not by the lineage numbers.
- **Life span.** Change the **Maximum age** (*Cell life cycle* group). It has one value for each color, so expand it with the plus button and change only the rows of the colors whose creatures evolve, as in [Maximum age](play-with-parameters.md#maximum-age). To find these colors, sort the lineage table of the **Statistics** window by **Avg generation**. The lineages at the top have reproduced over many generations, and the **Customizations** column shows their colors. Shorter lives make room for new creatures sooner. Watch whether **Avg generation** rises faster and whether the creatures still reproduce before they die.
- **Hunting.** Lower the entry in the row of the hunter color and the column of the prey color in the **Food chain color matrix** (*Cell type: Attacker* group). In *Vortices/Base*, these are the red row and the green column, see [Food chain color matrix](play-with-parameters.md#food-chain-color-matrix). Watch whether the prey spread and whether the hunters survive. **Attack strength** is not suitable for this. It acts on every attacker, also on the attacker cells with which creatures feed on plants or free cells, so lowering it can weaken the prey as well.
- **Mutation rates.** **Tools > Mass operations** (**Alt+H**) gives every genome in the world the same mutation rates. In its **Mutation rates** group, tick the checkbox, click **Edit (N active)**, set the rates, then click **Adopt**. Make sure that **Restrict to selection** and the other operations are unticked, then click **OK**. Afterwards the simulation is paused and the plots of the **Statistics** window start again, so press **Space** to continue. In the presets, the rates then keep evolving from the new values. Watch how fast new lineages appear and whether the creatures keep working. See [Mutation rates](mutations.md#mutation-rates).

> **Note:** **Load flashback** also restores the **External energy amount** and the mutation rates in the genomes. If you vary one of them, set it again after each **Load flashback**.

Changes to the world itself, such as walls or zones with other rules, are described in [Shaping the environment](#shaping-the-environment).

Two variations of *Hanging Garden/Base* are ready-made in the folder *Evolution/Presets/Hanging Garden/Variations*. *Barrier* adds a wall that splits the garden in two. *Predator* extends the garden across the whole world and adds a predator species, so it changes more than one condition at once. Their results are *Hanging Garden/Snapshot1* after 17 million and *Hanging Garden/Snapshot3* after 78 million time steps. *Hanging Garden/Snapshot2*, the result of the unchanged preset, was saved after 134 million time steps. These results show what each world can produce, but they are not a controlled comparison. For a fair comparison, run a preset and its variation for the same number of time steps.

To keep a variation, save it under a name of your own with **Simulation > Save** (**Ctrl+S**), see [Files and command line](files.md#opening-and-saving).

## Ingredient 1: Replicators

A replicator is a creature that builds copies of itself. The creatures that evolve in the presets are replicators already, so this section matters when you design your own. In the genome of a replicator, a constructor builds the root gene (gene 0) with **Separation** switched on, so that the finished copy detaches as a new creature. [Your first creature](first-creature.md#step-7-let-it-reproduce) shows how to create one. Important settings of the constructor:

- **Auto trigger interval** sets how often the constructor tries to build the next cell. Smaller values mean faster reproduction.
- **Provide energy** decides whether the constructor pays only for each new cell (*Cell only*) or also gives the constructors inside the offspring an energy reserve for building their genes (*Transitive cells*). Inside the offspring, a constructor that builds the root gene receives no reserve, so the offspring has to obtain the energy for its own reproduction elsewhere. See [Genomes and construction](genomes.md#energy-for-construction).
- **Separation** must be on for the constructor that builds the offspring. Constructors that build parts of the creature's own body keep it off.

## Ingredient 2: Variation

Mutations change genomes at random. A creature mutates its genome once, when it starts to build its first offspring, and passes the mutated genome on to all of its offspring. A seed created in the genome editor passes on its genome unchanged.

The mutation rates are stored in every genome, so different creatures can mutate differently. In a new genome, every kind of mutation has a probability of zero. To set the rates of a genome, click **Edit (N active)** in the **Mutation rates** row of the genome editor. **Tools > Mass operations** (**Alt+H**) gives all genomes in the world the same rates. Probabilities between 0.001 and 0.01 are a reasonable starting point. Rates that are too high destroy working genomes faster than selection can keep up.

The rates can evolve as well. With [meta-mutations](mutations.md#letting-evolution-choose-the-rates), the probabilities change slightly whenever a creature starts to build its first offspring, even if they are zero. The sigma parameters in the *Meta-mutations* groups of the simulation parameters set how much. They are 0 by default, which keeps the rates fixed. The evolution presets use meta-mutations, so their creatures need no rates set by hand.

[Mutations](mutations.md) describes every kind of mutation and how the rates are set.

## Ingredient 3: Selection

ALIEN does not score the creatures with a fitness function. Selection arises automatically when resources are limited. In ALIEN, the central resource is **energy**. Every new cell costs energy, so a population can only grow as long as energy is available. Creatures that gather energy more efficiently produce more offspring.

There are two basic ways to supply energy:

- **External energy pool.** The *Guided energy supply* parameter group controls an energy pool outside the world. Constructors draw energy from it when they build new cells (**Inflow for constructors**), and radiation sources can draw from it to emit energy particles (**Inflow for sources**). When cells release energy, a part of it flows back into the pool (**Backflow**). This creates a cycle. As long as the **External energy amount** is finite, the total of internal and external energy stays constant.
- **Energy in the world.** Energy particles (for example from radiation sources), free cells and the cells of other creatures are food. Creatures with sensors, attackers and digestors can collect it. This leads to plants, herbivores and predators.

To keep evolution going, old creatures must make room for new ones. Setting a **Maximum age** for cells (*Cell life cycle* group) ensures that creatures eventually die and return their energy.

To see how a different energy supply or life span changes evolution in a preset, see [Varying a preset](#varying-a-preset).

## Shaping the environment

The environment determines which creatures succeed. Some possibilities:

- **Layers** change parameters in parts of the world, for example a zone with higher friction, a death zone with a high **Minimum energy** or strong radiation, or a current that carries creatures along. See [Simulation parameters](simulation-parameters.md#layers-and-radiation-sources).
- **Radiation sources** emit energy particles at places you choose, which creates fertile spots.
- The **Food chain color matrix** (*Cell type: Attacker* group) decides which colors can eat which. Together with customization mutations it allows complex food webs.
- **Solid structures** such as walls, rocks and labyrinths divide the world into habitats.

The presets show what the environment can do. *Hanging Garden* uses layers for gravity and storms, and its *Barrier* variation splits the garden with a wall. In *Matrix*, thin walls divide the world into 100 chambers. In *Hydrothermal Vents*, drifting dead zones pull at everything nearby. Walls and other solid structures are drawn in edit mode, see [Sandbox and editing](sandbox.md).

## Your own experiment from scratch

This recipe starts from an empty world. It needs a working replicator, suitable mutation rates and a balanced energy supply at the same time, so it builds on the other chapters. [Change a creature](change-a-creature.md) and [Your first creature](first-creature.md), which come later in **Go further**, introduce the genome editor, seeds and mutation rates that the recipe needs. [Your first creature](first-creature.md#step-7-let-it-reproduce) also shows how to build a replicator. Try the recipe after you have varied a preset and worked through both chapters.

1. Open a replicator genome in the genome editor (**Alt+W**). It can be your own design, a saved genome or the genome of an evolving creature from a preset. The DNA button in the lineage table of the **Statistics** window opens such a genome. The genome editor keeps its tabs when you create a new world.
2. Save the current world if you want to keep it. Then choose **Simulation > New** (**Ctrl+N**). Enter a size, for example 1000 x 600, and an **Energy** of 1,000,000 for the external energy pool. Switch off **Adopt parameters**. Otherwise, the new world takes over all simulation parameters of the current world, including its layers and radiation sources. The dialog remembers this setting. **OK** replaces the current world without asking.
3. Set mutation rates in the genome, for example a probability of 0.005 for neuron, connection weight and cell type property mutations and 0.001 for add node and delete node mutations. Alternatively, set all sigma parameters in the *Meta-mutations* groups to 0.0002 and let the rates evolve. See [Mutation rates](mutations.md#mutation-rates).
4. In the simulation parameters (**Alt+4**), set **Maximum age** to about 50,000 time steps and **Backflow** to 0.8, so that the energy of dead cells mostly returns to the pool.
5. Place a few seeds with **Create seed with energy** in the tool bar of the genome editor. Each seed appears in the middle of the view, so move the view a little between seeds. Then run the simulation with **Space**.
6. Watch the **Statistics** window. If the population explodes, reduce the **External energy amount** or the **Inflow for constructors**. If it dies out, increase them or give the creatures more time to reproduce. See [Troubleshooting energy](energy.md#troubleshooting-energy).

The preset *Hanging Garden* follows this pattern. It uses an external energy pool with 12 million energy units, a backflow of 0.8, maximum ages between 120,000 and 500,000 time steps and meta-mutations of 0.0002. It also adds layers with gravity and storms, which vary the conditions across the world. Saving a copy of a preset and varying it is often easier than starting from zero, see [Varying a preset](#varying-a-preset).

## Tips

- Save your experiment regularly, or switch on autosave as described in [Let it run](watch-a-world.md#let-it-run). Autosave is switched off whenever ALIEN starts or a simulation is created or opened, so switch it on again for every run. See [Autosave](files.md#autosave).
- Use **flashbacks** in the **Temporal control** window to try out changes and to return to an earlier state of the world. **Load flashback** restores the world, the **External energy amount** and the positions of moving layers and radiation sources, but keeps all other simulation parameters. To set them back, click the revert button next to each changed parameter (tooltip **Revert changes**).
- Running experiments for days is easier with the [command line interface](files.md#command-line-interface), which runs a simulation file without any window.
- Ask an AI agent to monitor the experiment, analyze the lineages and suggest parameter changes. [Work with AI agents](ai-agents.md#example-prompts) has example prompts for evolution experiments.

The next chapter, [Change a creature](change-a-creature.md), shows how to open the genome of a living creature, change it and put the result into the world.
