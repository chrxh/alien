# Your first creature

In this tutorial you design a small creature in the genome editor, bring it to life and make it search for food. In the last step it also reproduces. The tutorial takes about 15 minutes. You learn how genes and nodes work, how signals flow through a creature and how a constructor builds offspring.

The tutorial starts from an empty world on purpose. Nothing else lives or moves in it, so you can watch your one creature alone and see the effect of each step. It works best after the chapters of **Start here**, which show how to run a world, move the view and use edit mode. They also show how the simulation parameters and the energy supply keep a world alive. In an empty world, your creature depends on both. [Change a creature](change-a-creature.md) is the easier route into creature design, because it starts from creatures that already work. The [How life works](how-life-works.md) chapter explains the ideas behind the steps.

## Step 1: Prepare an empty world

A small, empty world makes it easy to watch your creature.

> **Note:** **Simulation > New** replaces the current world at once, without asking and without saving it. **Load flashback** cannot bring it back either, because ALIEN creates a new flashback for the new world. To keep the current world, for example with parameters that you have changed, save it first: press **Ctrl+S**, enter a **Name**, choose *My simulations* under **Save to** and click **Save**. A Featured world can also be opened again from the **Browser**, in its original state.

1. Choose **Simulation > New** (**Ctrl+N**). The **New simulation** dialog opens.
2. Enter a **Width** of 600 and a **Height** of 400.
3. Set **Energy** to 100000. This fills the [external energy pool](energy.md#the-external-energy-pool), which holds energy outside the world. Seeds and creatures take energy from it when they build new cells. 100000 is enough for about 160 creatures of the kind built here.
4. Switch off **Adopt parameters**. Otherwise the new world takes over all simulation parameters of the current world, including its layers and radiation sources, and your creature may behave differently than described here. The dialog remembers this setting.
5. Click **OK**.

The world is empty and paused. Zoom in a little so that the middle of the world fills the screen.

## Step 2: Open the genome editor

Choose **Editor > Genome editor** (**Alt+W**). If the editor disappears instead, it was already open, so press **Alt+W** again. If the editor shows a genome that you opened or changed before, click **+** at the right end of its tab bar. This creates a new genome in a tab of its own.

A new genome has a randomly generated name. The editor is divided into three columns:

- **Left:** the properties of the whole genome and below them the **Structure**, a list of all genes and their nodes. The new genome contains one gene, *Gene 0*, with a single node.
- **Middle:** the properties of the gene or node that is selected in the structure list.
- **Right:** the **Phenotype** tab with a live preview of the creature. A second tab, **Gene network**, shows which genes build which other genes.

![The genome editor after step 4: genome and structure on the left, properties of the selected node in the middle, preview on the right](images/genome-editor-layout.png)

## Step 3: Build a body

The creature will be a short chain of six cells.

1. Click **Gene 0** in the structure list. The middle column shows the gene properties. The **Shape generator** is *Segment*, which arranges the cells in a line. Keep this setting.
2. Click the **Add node to the selected gene** button five times. It is the second button below the structure list and shows a plus sign in a square. The first button, a plus sign in a circle, adds a gene instead. The gene now has six nodes, *Node 0* to *Node 5*. Its row in the structure list shows *6-Segment*, and the preview shows a chain of six cells.

Every node becomes one cell. The cells are built in the order of the nodes.

## Step 4: Add a sensor and muscles

Next, assign the cell types.

1. Click **Node 5** in the structure list. In the middle column, set **Type** to *Sensor*. Under **Type-specific properties**, set **Mode** to *Detect energy*. This cell will look for concentrations of energy particles.
2. Click **Node 0** and set **Type** to *Muscle* and **Mode** to *Direct movement*.
3. Repeat the previous step for **Node 1** to **Node 4**.

The structure list now shows *Muscle* for nodes 0 to 4 and *Sensor* for node 5.

Here is how the finished creature works. Cells pass information to each other as **signals**. A signal consists of eight numbers, the channels #0 to #7. Every 6 time steps, each cell reads the signals of its neighbors and outputs a signal of its own. By default, a cell copies the signal of its neighbor at the next node, so signals flow from the last node towards node 0. In this creature:

- The sensor at node 5 scans its surroundings. If it finds energy particles, it writes a 1 into channel #0 of its signal and their direction into channel #1.
- Each muscle copies the signal of its neighbor, so the signal travels along the chain down to node 0.
- A muscle in *Direct movement* mode accelerates its cell in the direction given by channel #1, with the strength given by channel #0.

As a result, the whole creature moves towards the food.

![The finished creature: the sensor reports the direction of the food, the muscles move towards it](images/tutorial-hunter.png)

## Step 5: Bring it to life

1. Click the **Create seed with energy** button in the tool bar of the genome editor. Its icon shows a seedling with a lightning bolt. The plain seedling, **Create seed**, and the seedling with two circular arrows, **Create spawning point**, do something else. A seed appears in the middle of the view. It is a single cell that builds creatures from the genome. The first creature costs no energy.
2. The genome editor and this documentation window may cover the seed. Drag them aside by their title bars, or press **Alt+W** to hide the genome editor. **F1** hides this documentation and brings it back.
3. Press **Space** to run the simulation. The seed builds one cell after another. After a few hundred time steps the creature is complete and detaches from the seed.
4. Press **Space** again to pause the simulation.

The seed stays in the world and keeps building more creatures, roughly one every 900 time steps, as long as the simulation runs. Each of them takes 600 energy from the external energy pool. Pause the simulation whenever you read on, so that enough energy is left for step 7.

Without food in sight, the sensor finds nothing and the creature drifts.

Zoom in on the creature and press **Alt+O**. The **Cell info overlay** labels each cell with its cell type when you zoom in far enough, so you can compare the creature with the structure list.

> **Tip:** The **Temporal control** window (**Alt+1**) shows how many time steps per second the simulation runs. If it runs too fast to follow, switch on **Slow down** there, see [Control time](watch-a-world.md#control-time).

## Step 6: Place food

1. If no tool bar is shown next to the round button in the lower left corner, press **Alt+E** to switch to edit mode.
2. Choose the **Disc-shaped object network** tool in the tool bar. The tool bar shows only icons. Hover over an icon to see its name.
3. In the option card above the tool bar, set **Material** to *Energy particles*, **Inner radius** to 0, **Outer radius** to 4 and **Energy** to 30. Set the inner radius first, because the outer radius cannot be smaller than the inner radius.
4. Left click in the world about 50 units away from your creature, which is about ten times its length. A glowing cloud of energy particles appears.
5. Press **Space** to run the simulation.

Your creature slowly accelerates towards the cloud. After a thousand time steps or more, it reaches the cloud, and its cells absorb the energy particles on contact. Usually the creature overshoots and comes back.

The absorbed energy becomes raw energy, which only digestor cells can turn into usable energy. This creature has no digestor, so the food only serves as a target here. [Energy](energy.md) explains how creatures live on food.

> **Tip:** Place more food at different spots and watch how the creature always heads for the nearest one. Sensors report the closest match they can see.

Pause the simulation before you continue.

## Step 7: Let it reproduce

A creature reproduces when one of its cells builds a copy of the root gene and releases it.

1. Return to the genome editor, or press **Alt+W** if you have hidden it, and click **Node 2**.
2. Set **Construction** to *0: Gene 0 (root)*. The node now carries a constructor that builds gene 0, the body of the creature itself. The construction properties appear in the middle column.
3. Switch on **Separation**. When the copy is complete, it detaches and becomes a new creature.
4. Delete the old creatures and the old seed. Changes in the genome editor do not change the creatures that already live in the world, and the old seed would keep building creatures with the old genome. Choose the **Select and move** tool in the edit mode tool bar, drag a rectangle around the old creatures and the seed with the right mouse button and press **Del**. Zoom out first if they are far apart. Food inside the rectangle is deleted as well.
5. Click **Create seed with energy** again.

Press **Space** to run the simulation. Building a cell costs energy, and the creatures get it from the external energy pool that you filled in step 1. Soon there are two creatures, then four, then many more. Not all of them come from reproduction, because the new seed keeps building creatures as well. When the pool is empty, the growth stops. The [Statistics](user-interface.md#statistics) window (**Alt+3**) shows the number of creatures and the remaining external energy.

If the external energy is already used up, create a new world as in step 1 and click **Create seed with energy** again. The genome editor keeps your genome.

To keep your creature, click **Save genome** in the tool bar of the genome editor, choose *My genomes* under **Save to** and click **Save**. The genome editor loses its tabs when ALIEN closes. See [Keep your creature](change-a-creature.md#keep-your-creature).

## What you have learned

- A **genome** consists of genes, and a gene consists of nodes. Every node becomes one cell.
- The **cell type** of a node determines what the cell can do.
- **Signals** flow from cell to cell, by default from the last node towards node 0. Put sensors at the end of a gene and the cells that act closer to node 0.
- A **seed** builds creatures from its genome. **Create seed with energy** builds the first creature without energy cost.
- A **constructor** that builds the root gene with **Separation** turns a creature into a replicator. It needs energy for every new cell.
- Changes in the genome editor do not change the creatures that already live in the world. A new seed builds creatures from the changed genome.

## Ideas for further experiments

- Change the sensor mode to *Detect creature* and click **Create seed with energy**. Watch whether the new creatures chase each other.
- Change the **Shape generator** of gene 0 to *Hexagon* or *Large Lolli* and watch the preview.
- Add a tail. Click **Add gene**, the plus sign in a circle below the structure list, and add a few nodes to the new gene. Then click **Node 0** of gene 0 and set **Construction** to the new gene. The preview shows the creature with its tail. To make the tail move, its cells must be muscles that receive a signal, see [Muscle](cell-types.md#muscle).

## Where to go next

- **Look inside other creatures.** Open a world from the **Browser**, for example *Evolution/Presets/Hanging Garden/Base*, and open the genome of one of its creatures as described in [Change a creature](change-a-creature.md). Look for sensors, muscles, digestors or constructors in it.
- **Release your creature in a living world.** The genome editor keeps your genome when you open another world. Place it there as described in [Put it into the world](change-a-creature.md#put-it-into-the-world) and watch how it fares. It has no digestor, so it cannot use the food of that world.
- **Let an AI agent design more.** Describe a more complex creature to an AI agent, for example one with a digestor that lives on energy particles. Then open its genome to see how the agent built it. See [Work with AI agents](ai-agents.md).
- **Watch evolution.** This small world is not set up for evolution. Its cells never die of age and no energy flows back into the external energy pool. Once the pool is empty, no new creatures are built, so nothing can evolve. Start with the presets in [Evolution experiments](evolution.md). [Mutations](mutations.md) explains the **Mutation rates** of a genome.
- **Create art.** The next chapter, [Generative art](generative-art.md), shows how to restyle the artworks of the **Browser** and how to grow shapes from genomes.
- **Look up the details.** [Cell types](cell-types.md) describes all abilities, [Genomes and construction](genomes.md) all genome settings and [Neural networks and signals](neural-networks.md) how cells process signals.
