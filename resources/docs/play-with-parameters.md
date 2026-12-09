# Play with parameters

The simulation parameters are the rules of a world. They decide, for example, how matter moves, how long cells live, how much energy flows in and how strong attacks are. You can change them while the world is running, and each change takes effect at once. Watching how life reacts is the fastest way to understand the dynamics of a world. Every change can be undone.

The experiments start with *Evolution/Presets/Hanging Garden/Base*, the world from [Getting started](getting-started.md). If a world other than Hanging Garden or *Matrix/Base* is open now, open Hanging Garden again as described there. The experiments on absorption and hunting use *Evolution/Presets/Vortices/Base*. If you opened *Evolution/Presets/Matrix/Base* instead, the experiments on the look, friction, maximum age, the death zone and the external energy amount also work there. Matrix has no gravity layers, so the gravity experiment does not carry over, and a wind layer there also pushes its thin walls. Each experiment tells you what to change, what to watch and how to undo the change.

## Before you change anything

Four tools undo changes. Get to know them before your first experiment:

- **Flashback.** ALIEN creates a flashback when a world is opened. **Load flashback** in the **Temporal control** window (**Alt+1**) brings back all objects and the time step of that moment. **Create flashback**, the button with the camera, replaces the flashback with the current state. There is only one flashback, and it is lost when ALIEN closes. See [Temporal control](user-interface.md#temporal-control).
- **Revert button.** Every parameter has a button with a curved arrow next to its control. Its tooltip reads "Revert changes". The button is enabled while the value differs from its reference value, which is usually the value at the time the world was opened. A click restores that value.
- **Copy parameters.** Press **Alt+4** to open the **Simulation parameters** window and click **Copy parameters** in its tool bar now, before your first change. Later, **Paste parameters** restores the whole set, including layers that you have added or deleted. The copy is kept until ALIEN closes.
- **Open the world again.** A double-click on the world in the **Browser** restores everything, but the progress of your run is lost.

> **Note:** **Load flashback** keeps your parameter changes, except the **External energy amount** and the positions of moving layers and radiation sources. To undo an experiment completely, revert the parameters, delete the layers that you added and then load the flashback.

> **Note:** **Settings > Save on exit** is on by default. When ALIEN closes, it saves the world with all changed parameters. The next start continues with them as the new reference values, so the revert buttons can no longer bring back the original values. To get them back, open the world from the **Browser** again.

## The parameter window

If the **Simulation parameters** window is not open yet, press **Alt+4** or choose **Windows > Simulation parameters**. Move the window aside so that you can still see the world.

- The **Overview** at the top lists **Base**, the layers and the radiation sources. **Base** holds the values for the whole world. Select an entry to show its parameters below. The magnifier in the **Position** column moves the view to a layer or radiation source.
- Type part of a name into the filter field above the parameters, for example *friction*. The filter searches only the parameters of the selected entry.
- Hover over the question mark after a parameter name to read what it does.
- Drag a slider to change its value. To type in a precise value, hold **Ctrl** and click the slider.

> **Note:** Many parameters have one value for each of the ten colors. Their controls have a plus button in front. While such a control is collapsed, a change sets all colors to the same value. If the colors have different values, the collapsed control shows the range of the values or the list of the options in use. Click the plus button to expand the control before you change single colors. See [Values per color](simulation-parameters.md#values-per-color).

A layer changes a parameter only in its own area, and only if the checkbox in front of the parameter is ticked. Where layers overlap, the later layer in the **Overview** wins. See [Layers and radiation sources](simulation-parameters.md#layers-and-radiation-sources).

Leave **Normal energy** unchanged. It is the cost of a new cell, and many other values refer to it. See [Energy](energy.md).

## Change the look

These two parameters only change how the world is drawn. They do not affect life, so they are safe to try.

### Object coloring

In **Base**, find **Object coloring** in the *Visualization* group. Click its arrow buttons until the control shows only *Lineage*, not *Lineage + Customization* and not a list such as *Lineage, Customization*. Each lineage, a group of related creatures, now has a color of its own. Watch which creatures are related. Then try *Creature*, which gives each creature its own color, and *Energy*, which shows the energy in shades of gray.

Revert the coloring afterwards. The revert button restores the setting of all colors.

### Glow

Set **Glow** in the same group to 1 and then to 0. Watch how the glow around bright objects changes. Revert it afterwards.

## Change the motion

Motion reacts at once. [Basic physics](sandbox.md#basic-physics) explains how objects move, and [Force field](simulation-parameters.md#force-field) lists the force fields of layers.

### Friction

In **Base**, set **Friction** in the *Physics: Motion* group to ten times its value. Watch whether creatures and loose matter slow down. Then try a tenth of the original value and watch whether they move faster.

Revert the value afterwards. Creatures that broke apart in the meantime need **Load flashback**.

### Gravity

Hanging Garden creates its gravity with two layers, *Gravity* and *Low Gravity*. *Low Gravity* covers a wide band across the world and replaces *Gravity* there, because the later layer wins. Select *Gravity* in the **Overview**. In its *Force field* group, set **Strength** to twice its value, or to 0. Then do the same in *Low Gravity*. Watch whether matter and creatures sink faster, or start to float without gravity. Other layers, such as the storms, keep their forces.

Revert **Strength** in both layers afterwards. Matter that drifted away comes back with **Load flashback**.

### Wind

1. Select the last entry in the **Overview**.
2. Click **Add parameter layer** in the tool bar. The new layer appears at the end of the list and as a tinted circle near the middle of the world.
3. In the *Force field* group of the layer, tick the checkbox in front of **Field type**. Click its arrow buttons until it shows *Linear*.
4. Set **Angle** to 90, which points to the right. Leave **Strength** at its default value at first. Stronger winds can sweep creatures against walls.

Watch whether objects inside the circle drift to the right. There the new layer replaces the gravity, because force fields do not add up and the later layer wins. A layer added while **Base** is selected becomes the first layer instead, and the layers after it can override the wind completely.

To undo, select the layer and click **Delete selected layer/radiation source**. The revert buttons cannot remove a layer. **Load flashback** brings back displaced matter but keeps the layer.

## Change life and death

These changes act over hundreds to thousands of time steps. Cells that have started dying keep dying after you revert a value. **Load flashback** brings them back. See [Cell life cycle](simulation-parameters.md#cell-life-cycle).

### Maximum age

In **Base**, find **Maximum age** in the *Cell life cycle* group and expand it with the plus button. Each row belongs to one color. Set one row that does not show *Infinity* to a tenth of its value. Choose a color that has a chip next to **Filter by customization** in the **Statistics** window (**Alt+3**). Only colors in use have one. Click this chip. If the table then counts few or no creatures, the creatures of this color have other colors as well, so click their chips too.

Cells older than the maximum age start dying. Watch whether the creatures of this color become fewer. If they die before they reproduce, the color can die out. Revert the value afterwards.

### A death zone

1. Add a layer as in the first two steps of the wind experiment.
2. In its *Cell life cycle* group, tick the checkbox in front of **Minimum energy** and set it to 150.
3. Tick the checkbox in front of **Decay rate of dying cells** and set it to 0.01.
4. Click the crosshairs button next to **Position (x,y)**. Move the mouse over the world and click where the zone should be.

Watch whether the cells inside the circle disappear within a few hundred time steps. Cells whose energy falls below the minimum start dying, and the decay rate decides how fast they disintegrate. Change these two values only in a layer, because in **Base** they act on the whole world.

To undo, delete the layer and load the flashback.

## Change the energy supply

Energy decides how much life a world can carry. Changes take thousands of time steps or longer to show in the populations. See [The external energy pool](energy.md#the-external-energy-pool).

### External energy amount

In **Base**, find **External energy amount** in the *Guided energy supply* group. It is the energy in the external energy pool, from which constructors and radiation sources draw energy. A constructor lets a cell build new cells, for example offspring and the plants of the garden. In Hanging Garden, the pool starts at about 12 million. **External energy** in the **Total energy** card of the **Statistics** window (**Alt+3**) shows how much is left. Because the amount changes while the world runs, its revert button can become enabled on its own.

To make energy scarce, set the amount to 0 while the pool still holds millions, for example soon after you have opened the world. Watch whether the garden regrows more slowly and whether the number of creatures falls over the next thousands of time steps. If the pool is almost empty already, setting it to 0 changes little. **Load flashback** brings back the amount that the pool held at the time of the flashback.

As long as the pool holds enough energy for all constructors, each of them receives its full inflow, so the size of the pool does not matter yet. In Hanging Garden, the pool usually runs low after about 100,000 time steps. From then on, constructors only receive the energy that flows back into the pool, and the total amount of energy in the world and in the pool limits how much life the world can carry. Halving or doubling the pool at the start of a run changes this total, so watch whether the number of creatures in long runs changes as well. [Varying a preset](evolution.md#varying-a-preset) shows how to compare such runs.

Do not drag the slider to its right end. It shows *Infinity* there, which means a pool that never empties. Its tooltip warns that too much external energy can produce masses of cells and slow down or even crash the simulation. The revert button and **Load flashback** both restore the pool.

### Absorption factor

Open *Evolution/Presets/Vortices/Base* from the **Browser** as in [Getting started](getting-started.md). It replaces the current world at once, so save that first with **Ctrl+S** if you want to keep it. When Vortices is open, click **Copy parameters** again, because the old copy holds the parameters of Hanging Garden. Vortices has more objects than Hanging Garden and can run more slowly. Its green grazers live on the energy particles of the radiation sources. Its red hunters cannot absorb these particles and must prey on the grazers.

In **Base**, expand **Absorption factor** in the *Radiation* group. It decides how much energy the cells of each color take from energy particles, which the glowing radiation sources emit. Set the row with the red color field to the value of the green row. Watch over tens of thousands of time steps whether the red hunters now live on the energy particles and how the green grazers fare.

Revert the value afterwards. To bring back the original populations, load the flashback.

## Change hunting

These experiments also use *Evolution/Presets/Vortices/Base*. Hunting shifts the balance between hunters and prey over thousands to tens of thousands of time steps. See [Cell type: Attacker](simulation-parameters.md#cell-type-attacker).

### Attack strength

In **Base**, set **Attack strength** in the *Cell type: Attacker* group to twice or half its value. Watch the plot **Avg attacks /1K** in the **Statistics** window, which shows the energy that creatures gain by attacks. Watch also whether the numbers of red and green creatures change. Values above about 0.17 make no further difference. Revert the value afterwards.

### Food chain color matrix

1. In the same group, click the **Edit matrix** button of **Food chain color matrix**. Each row stands for the color of the attacking cell, each column for the color of the attacked cell.
2. Hold **Ctrl** and click the entry in the red row and the green column. Type half its value, or 0.
3. Click **Adopt**.

Watch whether the hunters become rarer and the grazers spread. The revert button of the matrix restores all its values.

> **Tip:** A layer can override the matrix in its area. With 0 in the red row and the green column, hunters inside the layer cannot gain energy from the grazers.

## Read the result

Each kind of change needs its own time to show:

- The look and the motion react at once.
- Changes to the energy supply and to hunting show in the populations over thousands of time steps.
- Evolution needs hundreds of thousands to millions of time steps.

Change only one parameter at a time, so that you know what caused the result. Note the **Total time steps** in the **Temporal control** window when you change something. Later you can tell how long the change has acted.

The **Statistics** window (**Alt+3**) shows how the populations develop. **Mode** chooses whether the plots cover the last time steps or the entire history. To follow one color, click its chip next to **Filter by customization**. The table then counts only the creatures whose genome has no other color, and the plots show these creatures if no lineage is selected. Click **All** to count all creatures again. See [Watch the population](watch-a-world.md#watch-the-population).

For long runs, start the simulation and switch to console mode with **Alt+C**, as described in [Let it run](watch-a-world.md#let-it-run). The plots of the last time steps are not recorded in console mode, so choose *Entire history* afterwards.

## Keep or discard changes

To keep the changed world, press **Ctrl+S**. In the **Save simulation** dialog, enter a **Name**, choose *My simulations* under **Save to** and click **Save**. ALIEN stores the world with all its parameters on this computer, and the **Browser** lists it under **My simulations**. The Featured world stays unchanged. See [Opening and saving](files.md#opening-and-saving).

To keep only the parameters, click **Save parameters** in the tool bar of the **Simulation parameters** window. It writes a *.settings.json* file, and **Open parameters** loads such a file into any world.

To discard your changes, revert them or click **Paste parameters**, and load the flashback. You can also open the world from the **Browser** again. Do this before you close ALIEN, because otherwise **Save on exit** keeps the changed parameters for the next start.

Now you know how the rules shape life in a world. [Work with AI agents](ai-agents.md) shows how an AI agent can explain a world, change its parameters for you and build more complex things.
