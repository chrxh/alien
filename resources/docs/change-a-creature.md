# Change a creature

Building a creature from nothing means setting up every cell, signal and constructor by hand. Changing a creature that already lives in a world is much easier. Its body already works, and one small change at a time shows what each setting does. This chapter shows how to place ready-made creatures, how to open the genome of a living creature, how to change it and how to keep the result.

All of this works in the world that you already have open, for example *Evolution/Presets/Hanging Garden/Base* from [Getting started](getting-started.md). An empty world is not needed. Selecting creatures needs edit mode, which **Alt+E** switches on and off.

## Place a ready-made creature

The **Browser** offers genomes as well as simulations. A genome from the **Featured** workspace is a quick way to add a new creature to the running world.

1. Move the view so that a free spot without dense matter is in the middle of the screen. The new creature grows there. See [Look around](watch-a-world.md#look-around).
2. Bring the **Browser** to the front, or press **Alt+B** if it is closed. Select the **Genomes** tab and the **Featured** workspace on the left.
3. Replace the text in the filter field with the name of the open world, for example *Hanging Garden* or *Matrix*. The genomes of a Featured world lie in the folder of that world, for example *Evolution/Presets/Hanging Garden/Tiny Creature*.
4. Double-click a genome. ALIEN downloads it and opens it in the genome editor. Nothing is placed in the world yet.
5. Look at the **Phenotype** tab on the right side of the genome editor. It shows the creature that the genome builds, simulated in a small world of its own.
6. Click **Create seed with energy** in the tool bar of the genome editor. Its icon shows a seedling with a lightning bolt. A seed appears in the middle of the view, where the windows may cover it.
7. Press **Alt+B** to close the **Browser** and **Alt+W** to hide the genome editor. **F1** hides this documentation and brings it back. Press **Space** if the world is paused.

The seed is a single cell. It builds the creature cell by cell, and the finished creature detaches and lives on its own. This first creature costs no energy, so it adds new energy to the world.

The seed never mutates, so this creature is built exactly from the genome shown in the editor. Mutations start with its offspring, at the **Mutation rates** stored in the genome.

The seed also founds a new lineage. It appears as a new row in the lineage table of the **Statistics** window, see [Watch the population](watch-a-world.md#watch-the-population).

> **Note:** The seed stays in the world after its first creature has detached. As long as it lives and gets energy, it keeps building further creatures with exactly the same genome. These creatures are not free. Depending on the world, the seed takes their energy from the [external energy pool](energy.md#the-external-energy-pool), which the other creatures also live on.
>
> To place a single creature, delete the seed once its first creature has detached. If the tool bar of edit mode is not shown, press **Alt+E**. Pause the world with **Space**, click the seed with the **Select and move** tool and press **Del**. This also removes a second creature that the seed may already be building.
>
> To place creatures again and again on purpose, use **Create spawning point** instead, see [Spawning points](energy.md#spawning-points).

## Open the genome of a creature

Every creature carries its genome. To open the genome of a creature on the screen:

1. If the world runs, press **Space** to pause it. Clicking is easier while nothing moves.
2. If no tool bar is shown next to the round button in the lower left corner, press **Alt+E** to switch to edit mode. Choose the **Select and move** tool in this tool bar.
3. Click a cell of the creature.
4. Press **Alt+F** or choose **Editor > Inspect genomes**. The genome opens in the genome editor.

If the selection contains several creatures with different genomes, each genome gets a tab of its own. The creature stays selected, which **Inject genome** needs later, see [Put it into the world](#put-it-into-the-world). [Follow a creature](watch-a-world.md#follow-a-creature) shows how to find and track a creature first.

The **Statistics** window offers a way without edit mode. Open it with **Alt+3** if it is closed. In its lineage table, click the button with the DNA icon in the **Creatures** column of a lineage. It opens the genome of the creature with the highest generation in that lineage, which is not necessarily the creature you watched. Nothing is selected this way.

## The genome editor at a glance

The genome editor shows each genome in a tab of its own, named after the genome. A `*` in front of the name and the **Unsaved changes** mark at the right end of the tool bar show that the genome was changed. Each tab has three columns:

- **Left:** the **Genome** group with the **Genome name** and the **Mutation rates**, and below it the **Structure** list. The list shows every gene with its nodes. Each node describes one cell, and the list shows its color and cell type.
- **Middle:** the properties of the gene or node that you clicked in the **Structure** list. The heading tells which one it is, for example **Selected: Node 3**.
- **Right:** the **Phenotype** tab with the preview of the creature, and the **Gene network** tab, which shows which genes build which. The preview follows every change while it runs.

**Gene 0** describes the body of the creature. Constructor cells build the other genes as limbs and further parts, and a constructor that builds gene 0 creates the offspring.

The buttons of the tool bar show only icons. Hover over a button to see what it does. The last four buttons put the genome into the world. **Inject genome** shows a syringe. **Create seed with energy** is the seedling with a lightning bolt. The plain seedling is **Create seed**, which places a seed that needs energy before it can build anything. The seedling with two circular arrows is **Create spawning point**. In a narrow window, the last buttons move into a menu behind three dots at the right end of the tool bar.

[Genomes and construction](genomes.md) describes the editor and all settings in detail.

## Make a small change

Changes in the genome editor affect only the genome in the editor. The world stays as it is until you put the genome into it. Two buttons of the tool bar help with trying:

- **Revert to save point**, an arrow turning back, returns to the last save point. The genome gets a save point when you open, save or inject it, and when you click **Create save point**, the camera next to the arrow.
- **Clone genome** opens a copy in a new tab, so the original stays available next to your version.

Start with a new **Genome name**, so that you can tell your version from the original. Creatures built from the genome carry this name, and **Save genome** suggests it.

**Colors.** Click **Change colors** in the tool bar. In the **Change color** dialog, untick **Restrict to selected gene** to change all genes, choose the color to replace on the left and the new color on the right, then click **OK**. The preview shows the new colors. To recolor a single cell, click its node in the **Structure** list and choose another **Customization** color in the middle column.

Colors are more than a look. Many simulation parameters are set per color. They decide, for example, how old cells can get, whether constructors receive energy from the external energy pool and which colors attackers can feed on. Watch whether your creature lives differently in the world.

**Body shape.** Click a gene with several nodes in the **Structure** list. Its row shows the number of nodes and the current shape, for example *6-Segment*. Choose another **Shape generator** in the middle column, for example *Hexagon*. The preview shows the new arrangement of the cells. Watch whether the creature still moves and feeds as before.

**Senses.** Look for a node with the cell type *Sensor* in the **Structure** list and click it. Under **Type-specific properties** in the middle column, change its **Mode**, for example from *Detect energy* to *Detect creature*. The settings of the new mode start at their default values. The body in the preview stays the same, because the mode only changes what the sensor detects. Watch the new creatures in the world instead. In the same way, the **Mode** of a *Muscle* node decides how the cell moves.

[Cell types](cell-types.md) explains every cell type and mode, and [Neural networks and signals](neural-networks.md) explains how the cells of a creature pass signals to each other.

## Put it into the world

Create a flashback first. Click **Create flashback** in the **Temporal control** window, which **Alt+1** opens if it is closed. There is only one flashback, so the new one replaces the previous one, for example the flashback that ALIEN created when the world was opened. If you do not like the result, **Load flashback** in the same window restores all objects of the world to this moment. Your genome stays in the genome editor.

Then put the changed genome into the world in one of two ways:

- **Create seed with energy** places a new creature that is built entirely from the changed genome. This shows the effect of a change most clearly. Move a free spot into the middle of the screen first, and delete the seed afterwards, as described in [Place a ready-made creature](#place-a-ready-made-creature).
- **Inject genome** gives the changed genome to the selected creatures, for example to the creature whose genome you opened with **Alt+F**. The button is disabled while no creature is selected.

Injecting does not rebuild a body, because every cell keeps the settings it was built with. The cells and offspring that the creatures build afterwards follow the new genome. The creatures keep their lineage, so the lineage table cannot tell changed and unchanged creatures apart.

Only creatures with a cell that you clicked, or with a cell inside a selection rectangle, get the genome. An offspring that is still under construction counts as a creature of its own. After a click on its parent, it keeps the old genome.

Press **Space** if the world is paused, and watch the result as described in [Follow a creature](watch-a-world.md#follow-a-creature).

> **Tip:** With **Object coloring** set to *Lineage*, the creatures of each lineage share a color. This helps to tell the creatures of your seed from the others. See [Change the look](play-with-parameters.md#change-the-look).

## Keep your creature

Click **Save genome** in the tool bar of the genome editor. Its icon shows a floppy disk. The **Save genome** dialog suggests the genome name as the name. Choose **My genomes** under **Save to** if it is not chosen yet, and click **Save**. The genome is stored on this computer. It appears in the **Browser** on the **Genomes** tab under **My genomes**, where a double-click opens it again. To store the genome as a file in another folder, choose **Other location** instead.

Save your genome before you close ALIEN, because the genome editor loses its tabs when ALIEN closes. **Save on exit** keeps the world with your creatures, but not the tabs. Also note that **Inject genome** removes the `*` and the **Unsaved changes** mark, although nothing was saved.

Uploading is optional and needs an account. **Community** under **Save to** shares the genome with everyone and announces it on the ALIEN Discord server. **My uploads** stores it on the server, where only you see it. See [Opening and saving](files.md#opening-and-saving) and [Sharing in the browser](files.md#sharing-in-the-browser).

The next chapter, [Sandbox and editing](sandbox.md), shows the tools for creating and shaping the matter of a world. To build a creature from nothing in an empty world, follow [Your first creature](first-creature.md). An AI agent can also make larger changes to a genome for you, see [Work with AI agents](ai-agents.md).
