# Sjekkliste: `sections/theory/cost.tex`

Tilbakemelding fra Claude Code, 2026-12-01. Lista sier bare hva som er galt eller mangler.
Linjenumrene gjelder fila slik den var 2026-12-01.

## 1. Faglige feil

- [ ] Linje 73: Multiclass cross-entropy er en sum over datapunkter, men koden bruker gjennomsnitt.
- [ ] Linje 52–57 og 73–79: Den binære delen har 1/N, men multiklasse-delen har det ikke.
- [ ] Linje 77–81: Gradienten med hensyn på z i utgangslaget mangler. Det er den backprop og JAX-testen bruker.
- [ ] Linje 62: Dimensjonene i `z_k = X^T Θ_k` går ikke opp.
- [ ] Linje 62: Det står ikke om uttrykket gjelder logistisk regresjon eller nettverket.
- [ ] Linje 73: y_ik er ikke definert.
- [ ] Linje 20–29: Regulariseringen er bare knyttet til MSE, men prosjektet bruker den med cross-entropy.
- [ ] Linje 22 og 27: «Θ(W, b)» sier at biasene straffes, men det gjør ikke koden.
- [ ] Linje 20: Det står «L2 norm», men leddet er den kvadrerte normen.
- [ ] Linje 93: «Sigmoid logit function» er feil navn.
- [ ] Linje 112–115: ReLU′ er ikke angitt i z = 0.

## 2. Struktur og innhold

- [ ] Linje 8–10: Setningen «with regards to and gradient descent» mangler ord.
- [ ] Linje 5–7: «Loss function» og «cost function» brukes om hverandre.
- [ ] Linje 12–19: MSE-delen brukes ikke i Project3.
- [ ] Linje 14: «and its derivative» er lovet, men den deriverte mangler.
- [ ] Linje 17: `‖y − XΘ‖` gjelder bare lineær regresjon.
- [ ] Linje 32–58: Den binære delen er lang i forhold til at prosjektet har 10 klasser.
- [ ] Linje 36: Teksten sier «for a single example», men formelen summerer over n.
- [ ] Linje 41: `\label{eq:BinaryCost}` peker på likningen for p_i, ikke på C.
- [ ] Linje 3 og 90: To subsections dekker begge aktiveringsfunksjoner.
- [ ] Linje 90–118: Softmax er ikke med blant aktiveringsfunksjonene.
- [ ] Linje 83: «Stability:» står som løs tekst.
- [ ] Teorien om SGD/Adam mangler.

## 3. Språk og notasjon

- [ ] Linje 9: «with regards to»
- [ ] Linje 61: «soft max»
- [ ] Linje 63: «the softmax functions is»
- [ ] Linje 76: «Which is summed over all data points and classes.» er en ufullstendig setning.
- [ ] Linje 104: «RELU»
- [ ] Linje 49 mot resten: både θ og Θ brukes.
- [ ] Linje 52–55: både n og N brukes.
- [ ] Linje 16, 22, 27, 107, 112: `MSE` og `ReLU` står i kursiv i matematikkmodus.
- [ ] Linje 17, 22, 27: `||` brukes som normtegn.
- [ ] Linje 30, 88, 118: Sidehenvisningene har «p.» og bindestrek ved sideintervaller.
