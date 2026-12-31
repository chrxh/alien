# Generative art

ALIEN renders every particle with light and color, and evolution and physics constantly produce new forms. This makes it possible to create pictures and animated scenes.

![An artwork from the browser: spiral organisms grown entirely from genomes](images/art.jpg)

This chapter starts with a finished artwork from the **Browser**. You change its look while it runs, paint its background, add lights and save pictures and videos. This needs no knowledge of creatures. The **Simulation parameters** window that you use for it is introduced in [Play with parameters](play-with-parameters.md).

Designing shapes from genomes and building scenes in an empty world are later topics. They come at the end of this chapter and often need the genome editor, which [Change a creature](change-a-creature.md) and [Your first creature](first-creature.md) introduce.

## Get inspired

The **Featured** workspace of the **Browser** contains artworks that are ready to watch and to restyle:

1. Press **Alt+B** to open the **Browser**. Select the **Simulations** tab and the **Featured** workspace on the left.
2. Type *Artwork* into the filter field above the pictures. The filter also matches folder names, so only the artworks *Orbital Reef*, *Shells* and *Hydrothermal Vents* remain.
3. Double-click *Artwork/Orbital Reef/Snapshot*. ALIEN downloads the world and replaces the current one without asking.
4. Press **Alt+B** to close the **Browser**.
5. Press **Space**. Every world opens paused.
6. Zoom in on the creatures and watch the scene for a while. [Look around](watch-a-world.md#look-around) explains how to move the view.

Each artwork comes in two versions. *Snapshot* shows the grown scene, after 73,000 to 266,000 time steps depending on the artwork. *Initial* shows the start, where the creatures are still growing. *Artwork/Shells/Initial* even starts with three single cells. Begin with a snapshot. The *Initial* versions are good for recording the growth as a video.

*Engine Demo/Marbled Paper* shows art made from fluids. Moving combs pull drops of paint into feather patterns.

See [Choose a world](watch-a-world.md#choose-a-world) for more about the **Browser**.

## Colors and light

The look of a world is set by the parameters of the *Visualization* group. They only change how the world looks, not what happens in it, so you can try them on any running world:

1. If the **Simulation parameters** window is not open yet, press **Alt+4**. Select **Base** in the **Overview** at the top if it is not selected.
2. Type *Visualization* into the filter field above the parameters.
3. Click the right arrow of **Object coloring** until it shows only *Lineage*, not *Lineage + Customization*. The cells of every lineage, a group of related creatures, now get a color of their own.
4. Drag the **Glow** slider to the right. Bright objects now shine more strongly.
5. Click the color button of **Background color** and choose another color.

To undo a change, click the revert button next to the parameter, as described in [Before you change anything](play-with-parameters.md#before-you-change-anything).

**Object coloring** can be set separately for each color. As long as the control is collapsed, the arrows change all colors at once. The plus button in front of it expands it into one row per color.

The group contains these parameters:

- **Background color** sets the color of empty space.
- **Customization colors** defines the palette of ten colors that all objects use. Changing a palette entry recolors every object of that color at once. This only changes how the color is displayed. Parameters that are set per color still apply to the same objects.
- **Object coloring** decides how objects are colored:
  - *Energy* draws all objects in gray. Energy particles keep their blue color.
  - *Customization* uses the palette color of each object.
  - *Lineage + Customization* keeps the palette color but shifts the hue slightly per lineage.
  - *Lineage* and *Creature* give every lineage or every creature its own color. Like *Lineage + Customization*, they only affect the cells of creatures. Other objects keep their palette color.
- **Glow** controls the bloom effect that makes bright objects shine.
- **Ray tracing** renders the world with [ray tracing](#ray-tracing).
- With ray tracing, **Light emission** sets how strongly everything that shines lights its surroundings. **Fluid reflectivity** sets how strongly the fluids reflect this light and the light of the radiation sources.
- **Borderless rendering** repeats the world like tiles, which is useful for seamless patterns.
- **Grid lines** draws a grid, which also appears in pictures and videos. **Mark reference domain** draws a frame around the world, but only on the screen.

The **brightness** of an object follows its energy. Objects with little energy look dim, objects with much energy look bright. Rocks and fluids with little energy therefore look dark, so bright creatures stand out in front of them. Connected solids appear as smooth surfaces with smooth outlines, so a rock shows its shading instead of its particles. The particles only become visible when you zoom in closely.

The look is stored with the simulation parameters of the world. **Save on exit** is on by default, so the next start of ALIEN continues the world with your changes. To keep a version of your own, save the world with **Ctrl+S**. To get the original back, open the world from the **Browser** again. See [Keep or discard changes](play-with-parameters.md#keep-or-discard-changes).

## Painted backgrounds

A layer is an area of the world with its own parameters. Its **Background color** tints the background of this area. Layers fade out at their edges, so several overlapping layers blend into soft color fields. To add a layer:

1. In the **Simulation parameters** window, clear the filter field and select the last entry of the **Overview**. A new layer is inserted after the selected entry, and later layers cover earlier ones.
2. Click **Add parameter layer** in the tool bar, the plus sign with a stack of layers. The new layer appears near the middle of the world and is selected. The magnifier button in its row of the **Overview** centers the view on it.
3. Click the crosshairs button next to **Position (x,y)** in the *Location* group. The layer now follows the mouse. Click into the world where it should stay.
4. Set its size with **Core radius** and **Fade-out radius** in the *Shape* group.
5. Choose its color with **Background color** in the *Visualization* group. A new layer already tints its area, because the checkbox in front of this parameter is ticked.

A layer with a force field also darkens the background along the height map of the field. A *Perlin noise* field changes over time, so the background turns into clouds that slowly change their shape while the simulation runs. To add such clouds to the selected layer:

1. Tick the checkbox in front of **Field type** in the *Force field* group and choose *Perlin noise* with the arrows.
2. Set its **Strength** to 0. Hold **Ctrl** and click the slider to type the value. At its default strength, the field also pushes all objects and energy particles in the layer.

**Spatial structure size** sets the size of the clouds, and **Temporal structure size** sets how slowly they change. **Show force field** in the *Visualization* group switches the clouds off.

A new layer stays until you delete it with **Delete selected layer/radiation source**, the minus sign in the tool bar. Its revert buttons only restore the values that it had when you added it. See [Simulation parameters](simulation-parameters.md#layers-and-radiation-sources) for all layer settings.

## Radiation sources as lights

A radiation source is a place where energy particles appear, which creatures can eat. With ray tracing, it also shines like a lamp. To add a radiation source:

1. In the **Simulation parameters** window, click **Add radiation source** in the tool bar, the plus sign with a sun. The new source is selected in the **Overview**.
2. Click the crosshairs button next to **Position (x,y)** in the *Location* group and click into the world where the source should stay.
3. Set its light with **Light color**, **Light brightness**, **Light range** and **Shadow strength** in the *Visualization* group.
4. If the source should only give light, set its **Relative strength** in the *General* group to 0.

A new source takes over a share of the energy that the world releases and emits it as energy particles. In a living world, this changes where food appears. At a **Relative strength** of 0, the source emits no particles but still shines.

**Show radiation center** highlights the area of the source in its light color. Without ray tracing, this highlight is all that you see of the light. The highlight also appears in pictures and videos, so switch it off if you only want the light.

How the light looks is described in [Light of radiation sources](#light-of-radiation-sources). The energy side of radiation sources is explained in [Energy](energy.md#radiation-sources). A source is deleted like a layer.

## Taking pictures

**Simulation > Save picture** saves the current view as a PNG file, without any windows:

1. Zoom and move the view until you like the composition. Press **Space** to pause at the right moment.
2. Choose **Simulation > Save picture**.
3. Enter the **Width** and **Height** of the picture in pixels, for example 3840 and 2160. **Adopt view size** takes over the size of the view.
4. Click **OK** and choose a name and a folder for the file.

The picture shows the same width of the world as the view. Its height follows from the ratio of **Width** and **Height**, so another ratio shows more or less of the world above and below. Larger values give a sharper picture of the same scene. The graphics card limits the size, and ALIEN shows a message if the picture cannot be saved. With ray tracing, the picture averages several frames for smoother edges.

> **Tip:** Grid lines, the highlighted areas of radiation sources and the labels of the **Cell info overlay** (**Alt+O**) also appear in pictures and videos. Switch off **Grid lines**, **Show radiation center** and the overlay if you want a clean picture.

**View > Render UI** (**Alt+U**) hides all windows and the menu bar. Press **Alt+U** again to show them. This is only needed for screen recordings with other programs, because pictures and videos from ALIEN never contain windows.

## Recording videos

The **Recorder** flies the camera along waypoints and records the simulation as an MP4 video, without any windows:

1. Open **Tools > Recorder** (**Alt+V**).
2. Zoom and move the view to the first shot. Click **Add waypoint**, the plus sign in the tool bar of the **Recorder**.
3. Zoom and move the view to the next shot and click **Add waypoint** again. Its **Duration** in the table is the time in seconds that the camera needs to get there. Click the value to type another one. Add further waypoints the same way.
4. Click **Play**, the triangle, to preview the flight. A paused simulation runs during the flight and pauses again at its end, because **Run simulation during flight** is on by default.
5. Make sure that ALIEN runs in full screen mode, because the video has the size of the view. If it runs in a window, press **F7**.
6. Click **Record video**, the video camera, and choose a name and a folder for the file.

**Stop**, the square, ends a recording early and keeps the frames recorded so far. When the video is complete, a message shows its file name.

The **Time-lapse** column speeds up the simulation in the video, while the camera keeps its speed. At 10x, the video shows ten times as many time steps per second. **Play** ignores the time-lapse. The status bar of the **Recorder** shows how many time steps the video covers, which helps to plan the recording of slow growth, for example of *Artwork/Shells/Initial*.

By default, the current time-lapse and zoom appear in the lower right corner of the video. Switch off **Show time-lapse and zoom** in the **Settings** of the **Recorder** to hide them. All options are described in [Recorder](user-interface.md#recorder).

## Ray tracing

With ray tracing, ALIEN shows the creatures as living tissue under a microscope. Zoom in closely on a creature to see it. If its cells look like tissue with wavy walls, ray tracing is active. Otherwise the **Ray tracing** parameter is off. This parameter is on by default and is saved with each simulation. Switching it off gives the normal view and needs less GPU time.

ALIEN uses the ray tracing hardware of the GPU if there is one. Without it, the picture looks almost the same, but the shadows are slightly softer.

For pictures and videos, these points matter most:

- On a dark background, the tissue glows as in a fluorescence microscope. On a bright background, it absorbs light as in a brightfield microscope and looks slightly embossed.
- Everything that shines lights its surroundings, see [Light and shadow](#light-and-shadow). **Light emission** sets the strength of this light.
- Radiation sources shine with a light of their own, see [Light of radiation sources](#light-of-radiation-sources).
- The image has no noise, even in motion, and does not change while the simulation is paused. **Save picture** averages several frames for smoother edges.

### Bodies and cells

Where three or four connected cells enclose an area, they form a translucent body with a soft, slightly irregular outline. The cells bulge gently out of it. Connections that are not part of such an area become thin strands, so chains of cells look like filaments. Only connected cells merge into one body. Cells without a connection stay apart, even when they touch.

Every cell shows wavy walls towards its neighbors. Zoomed in further, a few small dark organelles appear. Each cell also shows a neuron, a small body in its middle with a branched dendrite towards every cell it is connected to. The dendrites reach the walls, where they interweave with those of the neighbors. These details stay with their cell while it moves.

The body and the dendrites become brighter in the color of the cell while channel #0 of its signal is positive or while the cell is attacked. The body then shines with a soft halo. Most cell types use channel #0 as their trigger, see [Sense, think, act](how-life-works.md#sense-think-act). The glow follows the signal with a short delay, so it does not flicker when the signal changes rapidly.

Zoomed out, every cell keeps its own color, so the cells of a body stay distinguishable. The tissue then fades into the normal view, so that small structures keep their details and the brightness stays the same.

### Feeding

Predators visibly feed on their prey. Small morsels in the color of the prey drift from the bitten cells into the attacker, the cell with which the predator bites. The attacker swallows the food in vesicles, small bubbles that wander into the connected [digestors](cell-types.md#digestor), the stomach cells of the creature. A digestor holds the food in a slowly turning vacuole, a larger bubble that shrinks while the digestor converts the food. The food has the color of the raw energy that prevails in the cell, which also includes absorbed energy particles. The bitten cells pale, become translucent and fray at their edges for as long as the attack lasts. All of this follows the time steps of the simulation and stands still when it is paused.

### Fluids

Fluids appear as a glowing nebula, while energy particles keep their normal look. Thin gas glows in saturated colors, dense gas shines towards warm white, and the edges of the clouds glow brighter. Glowing fluid particles shine as sparks. The nebula reflects the light around it as strongly as the **Fluid reflectivity** parameter allows.

### Light and shadow

The fluids, the energy particles and the cells shine in their colors and light everything around them. Cells with much energy shine most strongly and stand out like lamps. Rigid solids only shine if they have much energy. The light appears as a soft glow in empty space and brightens the sides of creatures and rocks that face it. Rocks, dense fluids and creatures block it and cast soft shadows. The light fades with distance.

**Light emission** sets the strength of this light. At 0, nothing lights its surroundings except the radiation sources. A dark **Background color** shows the light best. The glow of active neurons stays in the cells, so the surroundings do not flicker.

### Light of radiation sources

The radiation sources shine from their areas. Their light illuminates the objects around them and lights the fluids as strongly as **Fluid reflectivity** allows. It also appears as columns of light in a faint haze. The objects in its path cast shadows. Cells and free cells tint the light that passes through them in their own colors, while solids and dense fluids only darken it. The shadows become softer the farther they fall. Within the area of a source, the light comes from all sides and casts no shadows.

The **Light color**, **Light brightness** and **Light range** parameters of each radiation source set in which color, how bright and how far it shines. Its **Shadow strength** sets how much of the light the objects and fluids in its path block. At 0, the light penetrates them completely and they cast no shadows.

## Color changes over time

The **Object color transition rules** let the colors of cells and free cells change over time. For each color, you define a target color and a duration in time steps. Cycles of colors make creatures shimmer or let the colors of a scene change gradually.

The rules are an expert setting. Open **Expert settings** at the bottom of the **Simulation parameters** window and tick **Object color transition rules**. The group then appears among the parameters of **Base**.

On creatures, the changes are only visible if **Object coloring** is *Customization* or *Lineage + Customization*. Solids, fluids and static objects keep their colors.

> **Note:** A transition changes the real color of a cell. Many parameters can be set per color, so in a living world the cells may also behave differently after the change. See [Object color transition rules](simulation-parameters.md#object-color-transition-rules).

## Let an AI agent help

An AI agent connected to ALIEN can build complex scenes for you, as described in [Work with AI agents](ai-agents.md). Describe the result in plain language, for example:

- "Find a beautiful view of the current simulation and take a screenshot of it."
- "Paint a slowly drifting nebula into the background of this world."
- "Grow fractal trees with flowers on a dark background and arrange them nicely."

The **Command log** in the **MCP server** window (**Alt+5**) lists the commands of the agent. It shows which parameters the agent changed, so you can adjust them yourself afterwards.

Some requests create a new world, which replaces the current one without asking. Save your scene with **Ctrl+S** first. More prompts are in [Example prompts](ai-agents.md#example-prompts).

## Growing shapes from genomes

> **Note:** Genome design is a later topic. It needs the genome editor, which [Change a creature](change-a-creature.md) and [Your first creature](first-creature.md) introduce.

Genomes determine the shapes that creatures grow. The easiest start is a shape that already exists:

- To see how the shapes of an artwork were grown, press **Alt+E** for edit mode and select cells of a creature. **Alt+P** inspects the creature, and **Alt+F** opens its genome in the genome editor.
- In the **Browser**, the **Featured** workspace of the **Genomes** tab holds the creatures of the artworks. Type *Artwork* into the filter field and double-click a genome, for example *Artwork/Orbital Reef/Moon Kelp*. It opens in the genome editor and does not change the world. [Place a ready-made creature](change-a-creature.md#place-a-ready-made-creature) explains how to put it into the world.

A few techniques for shapes of your own:

- **Shapes.** Every gene has a shape generator: *Segment*, *Triangle*, *Rectangle*, *Hexagon*, *Tube*, *Large Lolli*, *Small Lolli* and *Zigzag*. Hexagons and lolli shapes make petals, discs and heads. Segments make stems and tentacles.
- **Branching.** A constructor with a higher **Number of branches** builds the same gene several times around its cell, up to six times. This creates stars and pinwheels. Each branch stays connected to the constructor cell, and a cell can have at most six connections, so the cell builds at most as many branches as it has free connection slots. **Number of branches** is only available without **Separation**.
- **Concatenations.** A constructor can build a gene several times in a row. Combined with a small angle at the first and last node, this produces curved stems and spirals.
- **Recursion.** A constructor that builds its own gene creates endless branching structures such as dendrites, lichen or fractal trees. Two such constructors at opposite angles give a tree.
- **Blossoms.** Give a node of the recursive gene a constructor that builds a flower gene. Every copy of the gene then grows a blossom, so the blossoms appear on every level of the tree and not only at its outer ends.
- **Free energy.** **Create seed with energy** builds the first creature without energy cost, so even large structures appear without any energy supply. Parts that the creature builds itself from genes other than the root gene are free as well if **Separation** is off, because they belong to the same creature. A recursive gene of this kind therefore keeps growing without any energy until it runs out of room or the creature starts to build offspring.
- **Offspring.** Copies of the root gene are new creatures and need energy, for example from the external energy pool. The available energy therefore limits how many of them are built.
- **Infinite age.** Keep the **Maximum age** at infinity for art, so that grown structures do not fall apart.

> **Note:** If the recursive gene is not the root gene, the genome editor shows the warning *Cycle avoiding the root gene*. In this case, the recursion is turned off in the genome as soon as the creature starts to build offspring, which stops the growth.

The [Genomes and construction](genomes.md) chapter explains every constructor setting.

## Ideas

The first ideas start from Featured worlds and only need this chapter:

- Open *Evolution/Results/Vortices/Snapshot2*, set **Object coloring** to *Lineage* and record a slow camera flight around a vortex.
- Open *Engine Demo/Marbled Paper*, give the **Customization colors** a palette of your own and record the patterns as they form.
- Open *Artwork/Hydrothermal Vents/Snapshot*, add a layer with a *Perlin noise* field of strength 0 and record a camera flight along the plumes.
- Open *Artwork/Shells/Initial* and record the growth of the shells with a high **Time-lapse**.
- Open *Evolution/Presets/Vortices/Base*, set **Object coloring** to *Lineage* and let the world run for a day. Watch how the lineages spread.
- Ask an AI agent to paint a nebula into the background of a Featured world or to find good views for a camera flight.

The following ideas build a scene of your own in an empty world. They are later projects. [Your first creature](first-creature.md) shows how to start in an empty world.

- Fill a world with a sparse fluid in several colors and let a layer with a *Radial* force field stir it into a galaxy.
- Grow a garden of fractal trees on rocks under a slowly changing nebula.
- Convert a drawing with the **Image converter** (**Alt+Y**) and place a static floor below it. Add a layer with a *Linear* force field and an **Angle** of 180 as gravity. Then lower the **Maximum force** until the drawing crumbles onto the floor.

> **Tip:** Rocks and fluids are drawn with the creation tools, see [Creating matter](sandbox.md#creating-matter). To shade a rock, draw its parts with different values in the **Energy** field of the option card. Dense fluids with high energy and a high **Glow** of their particles wash out to white. This **Glow** is a setting of the creation tool, not the **Glow** parameter of the bloom effect. For colorful fluids, set a low **Energy** per particle, for example 10 to 15, and a **Glow** of at most 0.4. Where the tool offers it, also set an **Object distance** of 1.2 or more.
