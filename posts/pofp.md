## Probability of a probability

Imagine three scenarios:

1. You are a fighter pilot and have forgotten whether the red or the green button fires the
   missiles.
2. You just flipped an irregular object with a red side and a green side.
3. You just flipped a coin with a red side and a green side.

In all three cases, before seeing any data you assign $P(\mathrm{red}) = 0.5$. In this superficial sense, all three priors look the same.

Now your jet fires a missile, and the irregular object and the coin land on red. Should one
observation update you equally in all three cases? Or are you more sure about the link between the
red button and the missiles than between the coin toss and the red side?

Let $\theta = P(\mathrm{red})$. The summary $\mathbb{E}[\theta] = 0.5$ throws away almost everything that matters. What differs is the distribution you have over the possible values of $\theta$:

$$
\theta \sim \operatorname{Beta}(\alpha, \beta), \qquad
p(\theta \mid \alpha, \beta) = \frac{\theta^{\alpha - 1}(1 - \theta)^{\beta - 1}}{B(\alpha, \beta)}.
$$

For all three priors, symmetry gives

$$
\mathbb{E}[\theta] = \frac{\alpha}{\alpha + \beta} = 0.5.
$$

The thesis of this post is that these 3 scenarios differ even though their prior summaries are
equal, because which part of the probability of the probability they assign high and low credence
to differs. And thus the simple Bayesian update rules all rationalists know will fail them
(because they all start with the same prior), but the rules Bayesian statisticians use work fine,
and the intuition behind them is what I hope to convey in this post.

### 1. The missile button: $\operatorname{Beta}(0.001, 0.001)$

![Prior for the missile button](https://raw.githubusercontent.com/jancr/blog-posts/master/posts/figures/pofp/prior_missile.png)
*Prior for the missile button[^deterministic]. All probability mass is near 1 and 0; the dotted line is the mean.*

This figure describes our missile prior. Here we are almost 100% sure
that either the green or the red button always fires missiles; we just don't know which one. Thus,
due to "symmetry" at the two extremes we arrive at the $p(red)=0.5$.

Notice the huge conceptual difference between the "probability of different probabilities" in the above distribution
and the fact that the best guess can be summarized as 50%. We do not expect the real answer to be
close to 50%, but because we don't really know if it is very close to 100% or 0%, if forced to
summarize our state of knowledge into one number it boils down to $p(red)=0.5$.

### 2. The irregular object: $\operatorname{Beta}(1, 1)$

![Prior for the irregular object](https://raw.githubusercontent.com/jancr/blog-posts/master/posts/figures/pofp/prior_irregular.png)

*Prior for the irregular object. The density is flat, so every interval of the same width gets the same probability.*

This figure may describe the irregular object. Here we imagine that we sort of suspect one side
might be more likely than the other, but due to our limited understanding of physics we don't have
a best guess for which side that is or what level of bias would result, so we use an
uninformative[^uninformative] prior and assign equal probability to all regions. Because all
regions are equally likely, this distribution can be summarized as $p(red)=0.5$.

### 3. The normal coin: $\operatorname{Beta}(50, 50)$

![Prior for the normal coin](https://raw.githubusercontent.com/jancr/blog-posts/master/posts/figures/pofp/prior_coin.png)

*Prior for the normal coin. The distribution is tightly concentrated near 0.5.*

Finally, this figure may describe our state of knowledge about normal coins. It looks very
symmetrical so we intuit that the bias is probably a small deviation from 50%,
but we do not know if the tiny bias is towards head or tail, and thus we again arrive
at $p(red) = 0.5$ as our summary.

### Updating on one red event on the summary scale

A cool fact about the beta distribution is that you can just add 1 to alpha or beta
when you observe a head or tail. Another cool fact is that you can collapse your probability of
probabilities back to a simple posterior $p(red)$ probability using this simple rule:

$$p(red) = \frac{\alpha}{\alpha+\beta}$$

Thus, after a single red outcome, we update our posterior in the 3 scenarios as follows:

* Missile: $\operatorname{Beta}(1.001, 0.001) \rightarrow p(red)=\frac{1.001}{1.002} \approx 0.999$.
* Irregular object: $\operatorname{Beta}(2, 1) \rightarrow p(red)=\frac{2}{3} \approx 0.667$.
* Coin: $\operatorname{Beta}(51, 50) \rightarrow p(red)=\frac{51}{101} \approx 0.505$.

Which aligns with the intuition that one event gives us a lot of knowledge about the missile and
little knowledge about the coin. This is because the effective sample size of the data is 1, but
the effective sample size of the prior of the missile is $0.002$ which is tiny, so the data
dominates our inference, whereas for the coin we have a strong expectation that it is close to 50%
and thus our 1 data point has little influence relative to our prior with its sample size of 100.

### Updating on one red event (full Bayesian posterior)

What is even cooler is that, because the beta distribution is a "probability of probabilities"[^sample-size],
we can plot our full posterior belief about the probability like this, starting with the irregular object:

![Irregular-object update](https://raw.githubusercontent.com/jancr/blog-posts/master/posts/figures/pofp/update_irregular.png)
*Prior, likelihood and posterior for the irregular object after one red event. Dotted lines mark prior and posterior means.*

Here we see a flat prior and a triangular likelihood from the object and the full distribution of
probabilities of probabilities, showing that the most likely bias is 100%, because that is most
likely to produce a red flip, but the posterior is very wide so we are very unsure about the range
of credible probabillities of the object after our one flip.

![Missile update](https://raw.githubusercontent.com/jancr/blog-posts/master/posts/figures/pofp/update_missile.png)
*Prior, likelihood and posterior for the missile button after one red event. Dotted lines mark prior and posterior means.*

With the missile we again see that both extreme regions are likely given our prior, but because our
one flip is very unlikely given green and very likely given red, it practically destroys half
of the prior and thus allows us to zoom in on the other part of the distribution. Thus, we are very
confident in the red button's relation to the missile.

![Coin update](https://raw.githubusercontent.com/jancr/blog-posts/master/posts/figures/pofp/update_coin.png)
*Prior, likelihood and posterior for the coin after one red event. Dotted lines mark prior and posterior means.*

With the expected fair coin we had a strong prior centred on 0.5. Our 1 observation is "much wider"
and thus only moves the evidence up a little.


### Footnotes

[^deterministic]: A deterministic button is in theory better modelled as a point mass at $\theta = 0$ or $\theta = 1$ than as a continuous Beta distribution. From a Bayesian epistemology point of view, though, $\operatorname{Beta}(0.001, 0.001)$ is preferable: if the button gets stuck, or the green button sometimes works, the prior still leaves a little mass on those possibilities and thus never gets trapped.

[^uninformative]: $\operatorname{Beta}(1, 1)$ is not privileged as "uninformative". Probabilities can also be expressed as log-odds, $\log\!\left(\theta / (1 - \theta)\right)$, and on that scale the improper Haldane prior $\operatorname{Beta}(0, 0)$ is uniform. Using Fisher information gives the Jeffreys prior $\operatorname{Beta}(0.5, 0.5)$ as the least informative prior across both parameterisations. We use $\operatorname{Beta}(1, 1)$ and probabilities here for pedagogical reasons.

[^sample-size]: The effective sample size $\alpha + \beta$ describes how sharply the prior concentrates on the probability scale; it is not a literal count of past flips. Change the scale (for example to log-odds) and "equal weight" means something different, but the fact that $1$ is much bigger than $0.002$ still gives the correct intuition.
