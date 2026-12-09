# Presentation script: Autoencoder representations and explainable reconstruction

**Presenter:** Olabode Ajayi  
**Suggested length:** 5-7 minutes

## Slide 1 - Introduction

> Good day, everyone. My name is Olabode Ajayi. My individual project focuses
> on autoencoder representations and explainable reconstruction for
> AstroConcepts NLP.
>
> Our group project studies how to assign Unified Astronomy Thesaurus concepts
> to astronomy papers using their titles and abstracts. A paper can have
> several concepts, so this is a multi-label problem. My presentation focuses
> on a related question: how can we compress text representations, visualize
> them, and understand what affects their reconstruction?

## Slide 2 - The problem

> Astronomy abstracts contain many different terms, and their numerical text
> representations can be high-dimensional. That makes them difficult to
> visualize and may make patterns hard to inspect.
>
> There are two challenges. First, we need a compact representation without
> losing too much information. Second, we need to understand the output of the
> model rather than treating it as a black box. I explored autoencoders for
> compression and LIME and SHAP for local explanations.
>
> It is important to distinguish this work from the group's classifiers. The
> results I present measure reconstruction of text features, not whether the
> system predicts the correct astronomy concepts.

## Slide 3 - My contribution and the shared implementation

> My Git-attributed work included the initial autoencoder visualization
> prototype and project organization, followed by a device-reporting update
> and a documentation edit. The prototype transformed the training text
> using TF-IDF and singular value decomposition, trained a two-dimensional
> autoencoder, and plotted the resulting representation.
>
> The later shared branch expanded the work with reusable autoencoder and
> explanation modules, validation-based model selection, a 32-dimensional
> model, and held-out evaluation. Those expanded artifacts first appeared in a
> commit authored under the EC2 Ubuntu account. I discuss the shared results
> here without claiming individual authorship of every component.

## Slide 4 - Approach

> The shared experiment first converts text into TF-IDF features. It then
> reduces those features to 300 dimensions using truncated singular value
> decomposition and normalizes each resulting vector.
>
> An autoencoder has two main parts. The encoder compresses the vector into a
> smaller latent representation, and the decoder tries to reconstruct the
> original 300-dimensional vector. The model learns by minimizing mean squared
> reconstruction error: lower error means the reconstructed vector is closer
> to the input vector.
>
> The experiment compared a direct two-dimensional bottleneck with a
> 32-dimensional bottleneck. The 32-dimensional representation was also
> projected to two dimensions with UMAP for visualization. UMAP was fitted on
> training data; it is a display tool here, not part of the reconstruction
> objective.

## Slide 5 - Results and interpretation

*Suggested visual: [training and validation loss](./figures/report-000.png).*

> On 3,328 held-out test papers, the direct two-dimensional autoencoder had
> a mean reconstruction error of approximately 0.002440. The
> 32-dimensional autoencoder had a mean error of approximately 0.000948.
>
> That is a reduction of about 61.1 percent relative to the two-dimensional
> model. The two-dimensional model achieved its best validation error at
> epoch 25, while the 32-dimensional model achieved its best at epoch 19.
>
> My interpretation is that the larger bottleneck retained more information
> needed to reconstruct the normalized SVD vectors in this experiment. The
> direct two-dimensional model is easier to plot, but its stronger compression
> comes with higher reconstruction error. These numbers do not establish that
> the 32-dimensional model predicts concepts more accurately.

## Slide 6 - Understanding the visualizations

*Suggested visuals: [direct 2D latent space](./figures/report-002.png) and
[32D representation projected with UMAP](./figures/report-004.png).*

> In these plots, each point represents a held-out paper, and colors show
> dominant true labels for display. The direct two-dimensional plot has a
> dense central region, while the UMAP plot offers another view of the
> higher-dimensional representation.
>
> These are qualitative diagnostics. Overlapping colors do not by themselves
> measure classification performance, and separated regions do not prove
> that the model will predict a concept correctly. The visual axes should
> not be interpreted as physical astronomical quantities.

## Slide 7 - LIME and SHAP explanations

*Suggested visuals: [2D LIME example](./figures/report-006.png) and
[2D SHAP example](./figures/report-008.png).*

> To explore explainability, the shared implementation used LIME and SHAP
> on an example sentence about galaxy evolution and star formation. LIME
> fits a simple local surrogate using perturbed inputs. SHAP assigns local
> contributions relative to a masked-text baseline.
>
> For the two-dimensional example, LIME highlighted words including "star"
> and "Galaxy," while SHAP ranked words including "evolution" and "star"
> highly. The rankings differ because the methods explain the output in
> different ways. A positive signed contribution raises the explained
> reconstruction error relative to the respective method's local
> explanation; a negative contribution lowers it.
>
> These explanations concern reconstruction error, not a UAT concept
> prediction. They are integration checks for one example per model, with no
> ground-truth labels. Even the aggregate plots cover only that one named case
> for each model and method, so they are not population-level evidence or
> causal explanations.

## Slide 8 - Outcomes, limitations, and next steps

> The main outcome is a clearer picture of the trade-off between compact
> visualization and reconstruction fidelity. The larger representation
> reconstructed the transformed text more accurately in this run, while the
> two-dimensional representation could be viewed directly.
>
> I learned that fair comparison requires validation separation and
> training-only preprocessing, and that an explanation must clearly state
> which output it describes. A limitation is that the explanation examples
> do not establish how well explanations generalize across real papers.
>
> Future work should evaluate explanations on a representative set of
> held-out papers, check their stability across random seeds, compare more
> bottleneck sizes, and test whether the representations improve a downstream
> classifier using held-out classification metrics.
>
> Thank you.

## Separate script - How we explore and explain models

*Use this as a standalone script for the supplied four-column slide; it is
separate from the eight-slide individual presentation above.*

> This slide summarizes four tools we use to explore and explain our models:
> SVD projection, autoencoders, LIME, and SHAP.
>
> First, **SVD projection** reduces the high-dimensional TF-IDF representation
> of each abstract to 300 dimensions. This gives us a more compact space for
> examining relationships among papers. We can inspect which terms contribute
> to SVD components, but the components are mathematical patterns rather than
> automatically defined scientific topics.
>
> Second, the **autoencoder** compresses those normalized SVD vectors through
> either a two-dimensional or a 32-dimensional bottleneck, then tries to
> reconstruct them. We measure the difference with mean squared error, or
> MSE. A higher error means the model reconstructed that paper's vector less
> accurately. It may be worth investigating, but it does not by itself prove
> that the paper is unusual, cross-topic, or incorrect.
>
> Third, **LIME** perturbs words in an input and fits a simple local
> surrogate to show which tokens influence the selected model output. In a
> classifier explanation, that output can be a concept probability; for the
> autoencoder, it is reconstruction error.
>
> Finally, **SHAP** uses Shapley-value-based attribution to estimate token
> contributions relative to a masked-text baseline. In this project it can
> explain a selected AstroBERT concept probability or an autoencoder's
> reconstruction error. The meaning of an upward or downward contribution
> depends on which output we are explaining.
>
> Together, these tools help us visualize representations and inspect local
> model behavior. Their explanations are not proof of causation or overall
> model accuracy.

## Separate script - Explainability in action: case study

*Use this as a standalone script for the supplied three-panel case-study slide.*

> This slide shows how LIME and SHAP help us inspect one example:
> "Galaxy evolution and star formation in molecular clouds." The first two
> panels explain AstroBERT's output for the concept **star formation**. The
> last panel explains a different output: an autoencoder's reconstruction
> error.
>
> On the left, **LIME** tests altered versions of the text and fits a simple
> local approximation. In this example, "star," "formation," and "Galaxy"
> have some of the strongest positive contributions to the selected
> AstroBERT output. The bars extending left indicate negative contributions.
>
> In the middle, **SHAP** estimates contributions using masked versions of
> the text. "Galaxy," "star," "clouds," and "formation" have strong positive
> contributions here. The two methods highlight several of the same words,
> although their rankings and attribution values are not identical.
>
> On the right, the chart uses LIME to explain **reconstruction mean squared
> error**, not the star-formation prediction. In this local explanation,
> positive contributions such as "star" increase the explained error, while
> negative contributions decrease it. A higher reconstruction error means
> the model reconstructed the input representation less accurately; it does
> not by itself prove that the paper is unusual or scientifically incorrect.
>
> The key message is that the meaning of an explanation depends on the
> output being explained. These are local results for one example, not
> causal proof, a performance benchmark, or evidence of bias.

**Presenter notes - verify the slide captions before presenting:**

- The slide states a star-formation score of 0.91. The saved AstroBERT case
  matching the plotted word influences records approximately **0.964**;
  confirm the source of the slide's number before quoting it.
- The slide describes the right panel as a 2-D autoencoder. The matching
  saved plot explains `reconstruction_mse_main` for a **smoke-test model
  with an 8-dimensional main bottleneck**, not its direct 2-D bottleneck.
  Correct the slide or verify its source before calling that plot 2-D.

## Sources and supporting material

- [Full individual report](./olabode-ajayi-final-project.pdf) and
  [editable report](./olabode-ajayi-final-project.Rmd).
- [Autoencoder and explainability code snapshot](../Code/README.md).
- Hinton and Salakhutdinov, [Reducing the Dimensionality of Data with Neural
  Networks](https://doi.org/10.1126/science.1127647), 2006.
- Ribeiro, Singh, and Guestrin, [Why Should I Trust You? Explaining the
  Predictions of Any Classifier](https://doi.org/10.1145/2939672.2939778), 2016.
- Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions*,
  2017.
