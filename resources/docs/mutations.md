# Mutations

A mutation is a random change to a genome. It can change a property, for example a weight of a neural network or the range of a sensor, or the structure of the genome, for example by adding or removing nodes and genes. Mutations are the source of variation in evolution. How they work together with replication and selection is described in [Evolution experiments](evolution.md).

## When genomes mutate

Mutations occur when a creature starts to build its first offspring. Its genome is copied and mutated once. From then on, the creature uses the mutated genome and passes it on to all of its offspring. Each offspring mutates the genome again when it starts to reproduce itself. A seed created in the genome editor passes on its genome unchanged.

ALIEN adds up how much the mutations change the genome of a creature, relative to the size of the genome. When this sum exceeds the **New lineage threshold** (*Mutations* group of the simulation parameters), the creature founds a new lineage and the sum starts again from zero. The creature inspection (**Alt+P** in edit mode) shows this sum as **Mutations (in lineage)** and the sum over the entire ancestry, which is never reset, as **Mutations (total)**. In the **Statistics** window, **Mutations /1K** shows how much the genomes change per 1,000 time steps.

## Mutation rates

The mutation rates are stored in every genome, so different creatures can mutate differently. Each kind of mutation has a main probability that decides how often it occurs: per node (**Node probability**), per gene (**Gene probability**) or per genome (**Genome probability**). In a new genome, every main probability is zero, so nothing mutates until you set rates or give the sigma parameters of the [meta-mutations](#letting-evolution-choose-the-rates) a value above zero.

To see or change the rates of a genome, open it in the genome editor. For a creature in the world, select it in edit mode and press **Alt+F**. The DNA button of a lineage in the **Statistics** window opens the genome of the creature with the highest generation in that lineage. In the left column of the genome editor, the **Genome** group contains the **Mutation rates** row with the **Edit (N active)** button. N is the number of kinds of mutation whose main probability is above zero, and the tooltip of the row lists them with their probabilities. The button opens the **Mutation rates** dialog with all rates. **Adopt** takes over the changes. **Copy** and **Paste** in the dialog transfer all rates to another genome or to the **Mass operations** dialog.

The genome editor changes only its own copy of the genome. Creatures in the world get the new rates only when you put the genome into the world, see [Change a creature](change-a-creature.md#put-it-into-the-world).

**Tools > Mass operations** (**Alt+H**) gives many genomes the same rates. In its **Mutation rates** group, tick the checkbox, click **Edit (N active)**, set the rates, then click **Adopt** and **OK**. Leave the other operations unticked, because the dialog remembers them from its last use. All genomes in the world get the new rates. With **Restrict to selection**, only the genomes of the selected creatures change. Without it, the simulation is paused afterwards, the plots of the **Statistics** window start again, and the current simulation parameters become the new reference values of the revert buttons. **Load flashback** in the **Temporal control** window brings back the genomes and their rates as they were when the flashback was created.

Every mutation is explained in detail in its tooltip. Probabilities between 0.001 and 0.01 are a reasonable starting point. Rates that are too high destroy working genomes faster than selection can keep up.

There are two groups of mutations: changes to properties and changes to the structure.

## Changes to properties

For each of these mutations you set a main probability per node or per gene and the strength of the change, for example **Weight change sigma**. Some also have probabilities for changes between fixed options: **ActFn change probability** for activation functions, **Constructor toggle probability** for adding or removing a constructor and **Enum change probability** for switches, selections and the shape generator. These probabilities only apply to the nodes or genes that the main probability selects. Each of these mutations comes in two variants, **Mutation rate 1** and **Mutation rate 2**, so you can combine frequent small changes with rare large ones.

| Mutation | What changes |
| --- | --- |
| Connection weight mutations | The weights with which a cell reads the signals of its neighbors |
| Neuron mutations | Weights, biases and activation functions of the neural networks |
| Cell type property mutations | The settings of the cell types, for example the range of a sensor |
| Geometry mutations | The stiffness and the shape generator of genes and whether a node restarts the construction |
| Constructor mutations | The settings of constructors. A constructor can also be added or removed |

## Changes to the structure

For these mutations you set only probabilities.

| Mutation | What changes |
| --- | --- |
| Cell type mutations | A node gets a different cell type |
| Cell type mode mutations | A cell type switches to a different mode, for example a sensor to another detection mode |
| Customization mutations | A node gets a different customization color (**Node probability**), or a customization color used in the genome is replaced everywhere by another one (**Genome probability**) |
| Void mutations | A node is toggled between void and a real cell type |
| Extend gene and Add node mutations | New nodes are added to genes |
| Trim gene and Delete node mutations | Nodes are removed |
| Copy and Move node section mutations | Groups of nodes are copied or moved to another place in the same gene or in another gene |
| Roll out and Compact gene mutations | The copies that concatenations build are written into the gene, or the gene is cut back to its first copy |
| Add, Duplicate, Delete and Swap gene mutations | Genes are created, copied, removed or exchanged |

## New nodes

A node created by an Extend gene, Add node or Add gene mutation gets a random cell type with a random mode. For everything else there are two equally likely cases. In the first case, the node gets the default settings of its cell type and the [default network](neural-networks.md#the-default-network). In the second case, the settings of the cell type and the connection weights are chosen at random, and the node gets a sparse random network. Only about 12 of the 192 weights of such a network differ from 0, and a bias or an activation function other than *Identity* is just as rare. Most of these networks therefore send no signal on channel #0 as long as they receive none.

With the default connection weights, signals flow from the end of a gene towards its start, so a new node usually sends only to the node before it. In half of the cases, the mutation also gives the nodes after the new node a random connection weight for it. For a node that is not the last one of its gene, this is the next node. For a new last node, these are the constructors that build the gene without separation and, with several concatenations, the first node of the gene. Which connection of such a cell leads to the new node is only decided during construction. The mutation therefore changes the connections that usually lead there: the second connection of the next node or of the first node and the second and third connection of a constructor. Other neighbors can sit at these connections as well.

## Rolling out and compacting

A Roll out gene mutation writes the concatenations of a gene into the gene itself. The gene then holds its nodes as often as its constructors build it in a row, the first node of each copy gets [Restart construction](genomes.md#node-properties), and the constructors build the gene only once. If the constructors use different numbers of concatenations, the gene is repeated by their greatest common divisor. Creatures built from the new genome keep their structure, but from then on each copy can mutate on its own. The copies only become active together when the whole gene is built.

The mutating creature itself keeps the old concatenations in the constructor cells it already has. After a roll out, it therefore extends body parts it has already built, and offspring that it builds from a rolled-out or compacted root gene get too many or too few copies.

A Compact gene mutation goes the other way. If the nodes before the first node with Restart construction fit into the gene a whole number of times, the gene is cut back to these nodes and the concatenations of its constructors are multiplied by this number. Differences between the copies are lost.

Both mutations leave out genes that an injector refers to. A gene is only rolled out up to 2000 nodes and only compacted while its constructors stay at no more than 100 concatenations.

## Letting evolution choose the rates

Instead of setting the rates by hand, you can let them evolve. If the **Apply meta-mutations** option in the **Genome** group of the genome editor is switched on, which is the default, the main probability of every kind of mutation also changes slightly when the genome mutates. This happens once per creature, when it starts to build its first offspring, even if no other mutation occurs. A genome whose main probabilities are all zero can therefore start to mutate. The strengths and the other probabilities, such as the **Enum change probability**, stay as they are.

How much the main probabilities change is set in the *Meta-mutations* groups of the simulation parameters, for example with **Neuron sigma**. These sigma parameters are 0 by default, so the main probabilities stay fixed. See [Simulation parameters](simulation-parameters.md#meta-mutations).

The evolution presets use this approach, so their creatures need no rates set by hand. To see the sigma parameters of a world, type *sigma* into the filter field of the **Simulation parameters** window (**Alt+4**). Over millions of time steps, successful lineages end up with different probabilities for each kind of mutation. The **Avg mutation rate** plot of the **Statistics** window shows how the average of all main probabilities develops.
