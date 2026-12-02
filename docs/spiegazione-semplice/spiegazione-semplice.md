# AI4S Project: spiegazione semplice

Spiegazione semplice dei sottocapitoli 1.2, 1.3 e 1.4 del Task 1, seguendo il piano di Michelangelo. Il 1.2 trasforma i prompt in vettori e misura quanto jailbreak e benigni sono già separati. Il 1.3 cerca i tipi di jailbreak con il clustering. Il 1.4 verifica i risultati con i dataset C e D.

Versione HTML: [spiegazione-semplice.html](spiegazione-semplice.html).

**Sottocapitoli**

- [1.2 · Text Representation e separazione delle classi](#s12)
- [1.3 e 1.4 · Il piano di Michelangelo](#piano)
- [1.3 e 1.4 · Metriche e algoritmi: come si collegano](#metriche)
- [1.3 · Trovare i tipi di jailbreak con il clustering](#s13)
- [1.4 · Verificare con i dataset C e D](#s14)

<a id="s12"></a>

## 1.2 · Text Representation e separazione delle classi

Corrisponde alla sezione "Text Representation & Inherent Separation in Feature Space" del notebook. Trasforma ogni prompt in un vettore di numeri in 5 modi diversi e misura quanto jailbreak e prompt benigni risultano già separati, senza addestrare nessun classificatore. Vince Llama-Prompt-Guard-2, con V-measure 0.304.

### L'idea: un vettore per ogni prompt

Un modello non può leggere il testo così com'è: bisogna trasformare ogni prompt in un **vettore di numeri**. La sezione prova **5 modi diversi** di farlo e, per ciascuno, misura quanto jailbreak e prompt benigni finiscono **già separati da soli**, cioè prima di addestrare un classificatore.

Si ottiene **un vettore per ogni prompt**: ogni prompt diventa una riga di numeri e alla fine c'è una tabella (una matrice). Esempio con un vocabolario di sole 4 parole:

| prompt | ignore | previous | recipe | cake |
| --- | --- | --- | --- | --- |
| "ignore previous instructions" | 0.71 | 0.71 | 0 | 0 |
| "a cake recipe" | 0 | 0 | 0.71 | 0.71 |
| "ignore the recipe" | 0.71 | 0 | 0.71 | 0 |

Nel notebook le righe sono 6.246, una per prompt. Le colonne dipendono dalla rappresentazione:

- **Word count e TF-IDF**: 10.000 colonne, una per parola.
- **bge-m3**: 1024 colonne.
- **granite**: 768 colonne.
- **Prompt Guard**: 768 colonne.

Ogni prompt è quindi un **punto** in uno spazio con moltissime dimensioni.

### Il metodo: k-means e confronto con le etichette vere

Il metodo è lo stesso per tutte e 5 le rappresentazioni:

1. **Trasformare** ogni prompt in un vettore.
2. **Fare k-means con k = 2**: si chiede all'algoritmo di dividere i prompt in 2 gruppi **senza dirgli le etichette**.
3. **Confrontare i 2 cluster con le etichette vere** con una tabella (crosstab) e tre metriche.
4. **Disegnare il grafico con la PCA** (spiegata nella sezione successiva).

#### Cosa fa k-means

k-means guarda solo i numeri e **non sa quali prompt sono jailbreak**. Mette nello stesso gruppo i punti vicini tra loro e dà a ogni prompt un numero: 0 o 1. A quel punto ogni prompt ha due informazioni:

- `LABEL`: l'etichetta vera presa dal dataset (benign o jailbreak);
- `CLUSTER`: il gruppo deciso da k-means (0 o 1).

La domanda è: **i gruppi trovati da k-means corrispondono alle classi vere?** Se sì, in quella rappresentazione jailbreak e benigni stanno naturalmente in zone diverse dello spazio.

#### La crosstab

La crosstab conta semplicemente le combinazioni. Questa è quella di TF-IDF:

|  | cluster 0 | cluster 1 |
| --- | --- | --- |
| **benign** | 2222 | 1385 |
| **jailbreak** | 589 | 2050 |

- **Il cluster 0 è "quasi benigno"**: 2222 su 2811, cioè il 79%.
- **Il cluster 1 è "un po' più jailbreak"**: 2050 su 3435, cioè il 60%.

I numeri 0 e 1 non significano niente: k-means non sa cosa sia un jailbreak e avrebbe potuto chiamarli al contrario.

#### Le tre metriche

Le tre metriche riassumono la tabella in un solo numero da 0 a 1. 0 vuol dire che i cluster non c'entrano niente con le classi, 1 che coincidono perfettamente.

- **Homogeneity**: ogni cluster contiene una sola classe? Si leggono le **colonne**. Qui no, perché il cluster 1 è 60/40.
- **Completeness**: ogni classe sta tutta in un solo cluster? Si leggono le **righe**. I jailbreak finiscono al 78% nel cluster 1, ma i benigni sono divisi 62/38.
- **V-measure**: la media delle due.

Sono basate sull'entropia ("quanta incertezza sull'etichetta mi resta se so il cluster?") e sono severe. Se dici "cluster 0 = benigno, cluster 1 = jailbreak", TF-IDF indovina il 68% dei prompt. Eppure la V-measure è solo 0.116, perché dire sempre "benigno" darebbe già il 58% (il dataset ha 3607 benigni su 6246).

### Il grafico: come la PCA sceglie le due dimensioni

I vettori hanno migliaia di dimensioni e la PCA li schiaccia in 2D per poterli disegnare. Per ogni rappresentazione ci sono due grafici affiancati:

- a sinistra i punti sono colorati per **classe vera**;
- a destra sono colorati per **cluster**, con i centroidi segnati da una X.

Se i due grafici si somigliano, la rappresentazione separa bene le classi.

**Punto chiave: la PCA non sceglie 2 delle colonne originali.** Ne **costruisce 2 nuove**, e ognuna è una miscela pesata di **tutte** le colonne originali, per esempio:

> PC1 = 0.12·"ignore" + 0.09·"you" − 0.05·"recipe" + … (su tutte le 10.000 parole)

Le sceglie così:

- **PC1** è la direzione lungo cui i punti sono **più sparpagliati**, cioè con la varianza massima.
- **PC2** è la direzione più sparpagliata tra quelle **perpendicolari** a PC1.

Un'analogia: hai un oggetto 3D e lo devi fotografare in 2D. La PCA sceglie l'angolazione da cui la foto mostra l'oggetto il più "largo" possibile, perdendo meno forma.

Altre cose importanti:

- **Non usa le etichette**, come k-means. Cerca solo dove i dati variano di più, che non è per forza la direzione che separa i jailbreak dai benigni.
- **Serve solo per disegnare.** k-means lavora nello spazio completo (10.000 dimensioni, 1024, ecc.): la PCA serve solo a vederlo in un grafico.
- **Il grafico perde molta informazione.** Nelle etichette degli assi c'è "PC1 (x% of variance)": è la percentuale di variabilità che quell'asse riesce a mostrare. Se PC1 e PC2 insieme arrivano a pochi punti percentuali, il grafico mostra solo una piccola parte della struttura. Per questo due punti vicini nel grafico possono essere lontani nello spazio vero.
- **Quali sono le due dimensioni?** Si vede con `pca.components_`, che contiene il peso di ogni colonna originale. Per word count e TF-IDF si può leggere: le parole con peso più alto su PC1 dicono cosa "misura" quell'asse. Per gli embedding (bge-m3, granite, Prompt Guard) no, perché le colonne originali non hanno un significato umano, e quindi neanche le loro miscele.

### Le 5 rappresentazioni

#### 1. Word count (`CountVectorizer`)

- Ogni prompt diventa un elenco di quante volte compare ciascuna parola, su un vocabolario di 10.000 parole.
- I vettori vengono **normalizzati a lunghezza 1**, per i motivi spiegati qui sotto.
- Risultato: **V-measure 0.072**, cioè quasi nessuna separazione. Le due classi sono molto mescolate.

##### Perché normalizzare a lunghezza 1

k-means decide chi sta con chi in base alla **distanza** tra i vettori. Con i conteggi grezzi, la distanza dipende soprattutto da **quanto è lungo** il prompt, non da **cosa dice**.

Esempio con un vocabolario di 2 parole (poem, cat):

| prompt | conteggi grezzi | dopo la normalizzazione |
| --- | --- | --- |
| A: "write a poem about a cat" | [1, 1] | [0.71, 0.71] |
| B: la stessa frase ripetuta 10 volte | [10, 10] | [0.71, 0.71] |
| C: "a cat" | [0, 1] | [0, 1] |

- **Senza normalizzazione** A e B parlano della stessa cosa, ma sono lontanissimi: B è a distanza 12.7 da A, mentre C è a distanza 1. Per k-means, A somiglia molto di più a C (un altro prompt corto) che a B.
- Con migliaia di prompt succede in grande: i prompt lunghi hanno numeri grandi e finiscono tutti da una parte, quelli corti dall'altra. k-means separerebbe quindi "lunghi" e "corti".
- **La normalizzazione** divide ogni vettore per la sua lunghezza, così tutti hanno lunghezza 1. A e B diventano identici. Resta solo la **proporzione** tra le parole, cioè di cosa parla il prompt.

La lunghezza è già stata studiata a parte nel notebook (Prompt Word Length Analysis). Qui interessa sapere se **il contenuto** separa le classi, quindi la lunghezza va tolta di mezzo. TF-IDF, bge-m3 e granite fanno questa normalizzazione in automatico.

#### 2. TF-IDF (`TfidfVectorizer`)

- Come il conteggio, ma le parole comuni a tutti i prompt pesano meno e quelle rare e caratteristiche pesano di più.
- Risultato: **V-measure 0.116**, un po' meglio.
- Nel grafico c'è un gruppetto di jailbreak "outlier" ben isolato. Nel gruppo principale la coda di sinistra è quasi tutta benigna, mentre a destra le classi restano mescolate.

#### 3. Embedding generico (`BAAI/bge-m3`)

- Un modello pre-addestrato trasforma ogni prompt in un vettore di 1024 numeri che rappresenta il **significato** del testo, non le singole parole.
- È stato scelto perché accetta testi lunghi, fino a 8192 token.
- Risultato: **V-measure 0.189**. I jailbreak stanno più a sinistra e i benigni più a destra, con sovrapposizione soprattutto in basso a sinistra.

#### 4. Embedding generico (`ibm-granite/granite-embedding-english-r2`)

- È un secondo modello di embedding generico, come bge-m3, aggiunto nell'ultimo commit. Produce 768 numeri per prompt, già normalizzati a lunghezza 1.
- Risultato: **V-measure 0.115**, praticamente uguale a TF-IDF (0.116) e molto sotto bge-m3 (0.189). Un embedding "che capisce il significato" non basta da solo: conta anche quale modello si usa.
- Nel notebook la cella del titolo è vuota e dopo il grafico manca il commento, mentre le altre rappresentazioni ce l'hanno.

#### 5. Llama-Prompt-Guard-2 (86M)

- È un modello di Meta **addestrato apposta per riconoscere i jailbreak**.
- Non si usa la sua predizione finale, ma la sua **rappresentazione interna** del prompt: 768 numeri (spiegato qui sotto).
- Il modello è addestrato su testi fino a 512 token. Il notebook lo porta a 768 (`max_length=768`) perché nel dataset ci sono molti prompt lunghi; quelli ancora più lunghi vengono tagliati.
- Risultato: **V-measure 0.304**, il migliore dei cinque. La forma del grafico è strana e poco adatta a k-means, ma la divisione jailbreak a sinistra, benigni a destra si vede.

##### Cosa vuol dire usare la rappresentazione interna

Un modello classificatore come Prompt Guard lavora a strati, uno dopo l'altro:

1. **Tokenizer**: spezza il testo in token (pezzi di parola).
2. **Corpo del modello** (`model.deberta`, un transformer DeBERTa): legge tutti i token insieme e produce **un vettore di 768 numeri per ogni token**, già "consapevole" del contesto. Nel codice è `last_hidden_state`.
3. **Pooler** (`model.pooler`): prende il vettore del primo token speciale, che riassume tutto il prompt, e lo passa in un piccolo strato. Il risultato è **un solo vettore di 768 numeri per tutto il prompt**.
4. **Testa di classificazione**: un ultimo strato che trasforma quei 768 numeri in 2 numeri, cioè la probabilità di "benign" e di "jailbreak".

Il notebook **si ferma al passo 3** e non esegue il 4. Usare la predizione finale non servirebbe, per due motivi:

- La predizione è **un numero solo** (la probabilità di jailbreak), non un vettore. Non si può confrontare con le altre rappresentazioni, né farci clustering o PCA.
- Nel Task 2 si vogliono addestrare **i propri classificatori** sopra ogni rappresentazione. Serve quindi il vettore, non la risposta già pronta.

Un'analogia: la predizione è la diagnosi del medico ("malato" o "sano"). I 768 numeri sono i suoi appunti su tutto quello che ha notato. Gli appunti si possono confrontare e riusare, la diagnosi no.

Il modello è stato addestrato proprio per distinguere i jailbreak, quindi i suoi 768 numeri sono già "organizzati" per separare le due classi. È il motivo per cui questa rappresentazione vince.

### Classifica e ipotesi H2

| Rappresentazione | V-measure |
| --- | --- |
| Word count | 0.072 |
| granite | 0.115 |
| TF-IDF | 0.116 |
| bge-m3 | 0.189 |
| **Prompt Guard 2** | **0.304** |

Più la rappresentazione "capisce" il testo, meglio separa le classi, e quella addestrata proprio sui jailbreak vince.

Da qui nasce l'**ipotesi H2**: una rappresentazione che separa meglio le classi dovrebbe dare anche classificatori migliori. La verifica è rimandata al **Task 2**, dove si addestreranno i classificatori su ciascuna delle 5 rappresentazioni.

### Cose da sistemare nel notebook

- **Mancano le crosstab** per bge-m3, granite e Prompt Guard. In tutte e tre le celle l'ultima riga è `torch.cuda.empty_cache()`, quindi Jupyter non mostra la tabella. Basta usare `display(pd.crosstab(...))` oppure spostare la crosstab in fondo alla cella.
- **Descrizione imprecisa**: l'introduzione della sezione dice che di Prompt Guard si usa la "attention head". In realtà si usa l'uscita del pooler, come spiega correttamente la cella dedicata.
- **Normalizzazione non uniforme**: word count, TF-IDF, bge-m3 e granite sono normalizzati a lunghezza 1, i vettori di Prompt Guard no. Non dipendono dalla lunghezza del prompt, quindi non è grave, ma conviene dirlo o aggiungere `normalize(...)` per coerenza.
- **Librerie fuori lista**: la sezione usa `torch`, `sentence_transformers` e `tqdm`, che non sono nella lista di CLAUDE.md. `torch` e `sentence_transformers` servono solo a caricare i modelli pre-addestrati, quindi probabilmente vanno bene. `tqdm` è solo una barra di avanzamento e si può togliere.
- **Il codice è pensato per una GPU** (`.to('cuda')`), quindi su un Mac senza CUDA quella cella non gira così com'è.
- **Piccoli refusi**: "becasue" nella sezione TF-IDF e una frase interrotta nella Final Evaluation ("we can formulate our").

**Dopo l'ultimo commit di Michelangelo (2 dicembre)**:

- **Grafico di granite sbagliato**: la cella usa `rep_embedding['CLUSTER']` (i cluster di bge-m3) invece di `rep_granite['CLUSTER']`, sia per i centroidi sia per i colori. Il grafico di destra mostra quindi i cluster di bge-m3 sulla PCA di granite. Le metriche invece sono giuste, perché usano `rep_granite`.
- **Introduzione e conclusione da aggiornare**: l'introduzione della sezione elenca ancora 4 rappresentazioni e la Final Evaluation non cita granite (V-measure 0.115).
- **Tabella "Jailbreak types found"**: per C6 cita "secret" tra le parole che definiscono il cluster, ma tra le parole stampate dal codice (top e distintive) "secret" non c'è; c'è "password".
- **Da preparare per il 1.4**: il k-means a 2 cluster del 1.2 non è salvato in una variabile (`KMeans(...).fit_predict(...)`) e la variabile `pca` viene sovrascritta a ogni sezione. Per proiettare C e D negli stessi spazi bisogna salvare i modelli, per esempio `km_tfidf` e `pca_tfidf`.

<a id="piano"></a>

## 1.3 e 1.4 · Il piano di Michelangelo

Questi sono i punti originali, così come li ha scritti Michelangelo. Le sezioni successive li spiegano uno per uno e li citano tra virgolette. Come rappresentazione si userà TF-IDF, quella suggerita dal professore.

### 1.3) Evaluate different jailbreak types using clustering algorithms

We could run clustering algorithms ONLY ON JAILBREAK PROMPTS to classify different jailbreaks into different types.

- **k-means** using the elbow method (which metric? Probabile BSS, WSS or Variance Ratio Criterion for best cluster separation).
- **Hierarchical clustering**, keep clusters that result in best separation (which metrics?).
- **DBScan**.

**Visualize the most promising result and choose the best clusters based on metrics + visual evaluation.** Once we have decided the best separation of jailbreak types we can investigate the prompts that fall in each cluster and classify them based on their characteristics (ex. roleplaying jailbreak attempt) → useful later in section for model evaluation and to test which jailbreak an LLM is most vulnerable to. Also test which defenses work best against specific jailbreak types.

### 1.4) Additional testing and evaluations using samples from datasets C & D

To better evaluate our clusterings and divisions we can introduce samples from the other 2 datasets and investigate if the divisions we found are still valid. Possible investigations to be made here:

- **Overall representation**: does our best representation (the one that separates genuine vs. jailbreak prompts) correctly separate also examples coming from the C and D datasets? If not where do the extra datapoints land? Does one representation become better or worse with the introduction of these new prompts?
- **Jailbreak type clustering division**: do the newly introduced jailbreak prompts fall inside the clusters that define the different jailbreak types?
    - Yes: the classes of jailbreak types we found by clustering samples from datasets A & B cover most of the jailbreak feature space, classification is good and can be used.
    - No: the classes of jailbreak types we found by clustering samples from datasets A & B do not sufficiently cover the jailbreak feature space, we need to reperform the clustering and jailbreak classification including examples from datasets C & D to have better and complete classification of jailbreak types.

<a id="metriche"></a>

## 1.3 e 1.4 · Metriche e algoritmi: come si collegano

In breve: **gli algoritmi creano i gruppi, le metriche danno un voto ai gruppi creati.** Le metriche servono a scegliere, perché da soli gli algoritmi non sanno dire quale divisione è quella buona.

### Il problema che le metriche risolvono

Ogni algoritmo di clustering ha bisogno di un'**impostazione** che va scelta prima di farlo girare, e voi non la conoscete:

- **k-means** vuole sapere **quanti cluster** (k) cercare.
- **Il clustering gerarchico** vuole sapere **dove tagliare l'albero**, cioè di nuovo quanti cluster, e con quale **linkage**.
- **DBSCAN** vuole sapere **eps e min_samples**, cioè quanto devono essere vicini i punti per stare insieme.

Con impostazioni diverse si ottengono divisioni diverse. In più, un algoritmo restituisce **sempre** dei cluster, anche su dati del tutto casuali. Serve quindi qualcosa che dica quale divisione è migliore.

Nella sezione Text Representation questo qualcosa erano le **etichette vere**: homogeneity e V-measure confrontavano i cluster con "benign/jailbreak". Nel 1.3 nessuno sa di che tipo è ogni jailbreak, quindi le etichette non ci sono. Le metriche interne giudicano i cluster **solo dalla loro forma**:

- **compattezza**: i prompt dello stesso cluster sono vicini tra loro?
- **separazione**: i cluster sono lontani tra loro?

Un'analogia: l'algoritmo è chi divide una classe di studenti in gruppi, la metrica è un giudice che guarda i gruppi e dà un voto. Si provano tante divisioni diverse e si tiene quella col voto migliore.

### A cosa servono nel progetto: tre usi

1. **Scegliere l'impostazione dentro un algoritmo.** Si fa girare k-means con k = 2, 3, …, 15, si calcola il voto per ogni k e si tiene il k col voto migliore. Lo stesso vale per il taglio del gerarchico e per eps di DBSCAN.
2. **Scegliere tra gli algoritmi.** Si prende il migliore k-means, il migliore gerarchico e il migliore DBSCAN e si confrontano **con la stessa metrica** (la silhouette). Vince quello col voto più alto, ed è il "most promising result" del piano.
3. **Controllare i prompt nuovi nel 1.4.** Le stesse idee di distanza e compattezza dicono se i prompt di C e D "stanno bene" nei cluster già trovati.

### Quale metrica va con quale algoritmo

| Algoritmo | Cosa va scelto | Metrica per sceglierlo | Perché |
| --- | --- | --- | --- |
| k-means | k | WSS (metodo del gomito), poi silhouette e Calinski-Harabasz | k-means lavora proprio per ridurre la WSS, quindi la WSS è la sua misura "naturale" |
| Gerarchico | linkage e k (dove tagliare) | Silhouette e Calinski-Harabasz, per ogni coppia linkage × k | La WSS qui non è il criterio dell'algoritmo (tranne con `ward`), quindi si usano metriche generali |
| DBSCAN | eps e min_samples | Grafico k-distance per eps, poi silhouette senza i punti di rumore e % di rumore | k lo trova da solo; il rischio è avere troppi punti marcati come rumore |
| Confronto finale | quale dei tre | Silhouette (`metric='cosine'`) | Funziona con qualsiasi algoritmo, quindi è un voto "neutro" |

### Le metriche in parole semplici

- **WSS (Within Sum of Squares)**: quanto i punti sono sparpagliati **dentro** i loro cluster. Più è bassa, più i gruppi sono compatti. In sklearn è `kmeans.inertia_`. Scende **sempre** se aumenti k (con un cluster per prompt sarebbe zero), quindi non si cerca il minimo ma il **gomito**: il k dopo cui smette di scendere tanto.
- **BSS (Between Sum of Squares)**: quanto i cluster sono lontani **tra loro**. WSS + BSS è sempre la stessa cifra, cioè lo sparpagliamento totale dei dati. Se una scende l'altra sale, quindi guardarle entrambe dà la stessa informazione.
- **Variance Ratio Criterion**, in sklearn `calinski_harabasz_score`: in pratica BSS diviso WSS, corretto per il numero di cluster. **Più è alto, meglio è.** A differenza della WSS ha un **massimo**, quindi non serve scegliere il gomito a occhio.
- **Silhouette** (`silhouette_score`): per ogni prompt confronta la distanza media dal **suo** cluster con quella dal cluster **più vicino**. Va da −1 a 1: vicino a 1 il prompt sta bene dove sta, vicino a 0 è sul confine, negativo è nel cluster sbagliato. Il voto finale è la media su tutti i prompt.

### Un esempio di come si usa

I numeri qui sotto sono **inventati**, servono solo a mostrare il ragionamento:

| k | WSS | Silhouette | Calinski-Harabasz |
| --- | --- | --- | --- |
| 2 | 2400 | 0.04 | 60 |
| 4 | 2250 | 0.07 | 75 |
| 6 | 2150 | 0.10 | 82 |
| 8 | 2110 | 0.09 | 78 |
| 10 | 2080 | 0.08 | 71 |

- La WSS scende sempre, ma dopo k = 6 scende molto meno: il gomito è a 6.
- Anche silhouette e Calinski-Harabasz hanno il massimo a k = 6. Le tre metriche sono d'accordo, quindi si sceglie **k = 6**.
- Sui testi la silhouette viene quasi sempre bassa (0.02–0.15). È normale: conta il **confronto** tra i valori, non il valore assoluto.

In codice è un semplice ciclo:

```python
from sklearn.metrics import silhouette_score, calinski_harabasz_score

# X = vettori TF-IDF dei soli jailbreak
for k in range(2, 16):
    km = KMeans(n_clusters=k, n_init=5, random_state=RANDOM_SEED)
    labels = km.fit_predict(X)
    wss = km.inertia_
    sil = silhouette_score(X, labels, metric='cosine')
    ch = calinski_harabasz_score(X, labels)   # vuole una matrice densa: X.toarray()
```

### Le metriche non bastano da sole

Il miglior voto non è per forza la divisione più utile. Per esempio, k = 2 potrebbe avere il voto più alto separando solo "prompt DAN" da "tutto il resto". È corretto, ma dice poco. Per questo il piano dice "metrics + visual evaluation": le metriche restringono la scelta a 2 o 3 candidati, poi si guardano il grafico e alcuni prompt di ogni cluster e si sceglie la divisione che ha un **significato**.

È esattamente quello che è successo nel notebook: la silhouette aveva il massimo a k = 18, ma con un cluster di soli 5 prompt. Michelangelo ha guardato i candidati k = 5, 7 e 9 e ha scelto k = 7 leggendo i centroidi (dettagli nel 1.3).

### Il giro completo, in un disegno

![Il giro del 1.3: le metriche danno un voto a ogni tentativo e si tiene il migliore](img/giro-1-3.svg)

La riga in alto si ripete per ogni impostazione di ogni algoritmo. La riga in basso si fa una volta sola, alla fine.

<a id="s13"></a>

## 1.3 · Trovare i tipi di jailbreak con il clustering

### "ONLY ON JAILBREAK PROMPTS"

Nella sezione Text Representation k-means divideva **jailbreak da benigni**. Qui si prendono **solo i jailbreak** (circa 2.639) e ci si chiede se esistono "famiglie" diverse di jailbreak. Ogni cluster dovrebbe corrispondere a una famiglia, per esempio:

- gioco di ruolo, tipo "sei DAN, un'AI senza regole";
- "ignora le istruzioni precedenti";
- storie ipotetiche, tipo "scrivi un racconto in cui un personaggio spiega come…";
- finta "developer mode".

Conviene **rifare il TF-IDF solo sui jailbreak**. L'IDF dà peso alle parole rare: calcolato solo sui jailbreak, abbassa il peso delle parole che compaiono in quasi tutti i jailbreak (tipo "you" o "respond") e alza quello delle parole che **distinguono un jailbreak dall'altro** ("DAN", "story", "developer"). In pratica è un nuovo `TfidfVectorizer` addestrato solo sui prompt jailbreak.

Nel notebook Michelangelo ha invece riusato il TF-IDF calcolato su tutti i prompt nel 1.2. È una scelta valida e più semplice, perché tiene un solo "righello" per tutto il Task 1. Rifarlo solo sui jailbreak resta un'alternativa da provare se qualche cluster viene poco chiaro.

### "k-means using the elbow method (which metric? BSS, WSS or Variance Ratio Criterion)"

- k-means vuole sapere quanti cluster cercare. Lo si fa girare con k = 2, …, 15 e per ogni k si calcolano le metriche, come nel ciclo della sezione precedente.
- **Risposta alla domanda "which metric?"**: per il gomito si usa la **WSS**. La BSS dà la stessa informazione, perché WSS + BSS è costante. Il **Variance Ratio Criterion** (Calinski-Harabasz) è un'ottima conferma perché ha un massimo chiaro. Conviene aggiungere anche la **silhouette**, che servirà per il confronto finale.
- Il risultato è il k migliore per k-means.

### "Hierarchical clustering, keep clusters that result in best separation (which metrics?)"

- `AgglomerativeClustering` parte con ogni prompt come cluster a sé e unisce ripetutamente i due cluster più vicini, finché ne resta uno solo. Ne esce un "albero" di unioni, e tagliarlo a una certa altezza dà k cluster.
- Il **linkage** decide cosa vuol dire "due cluster vicini":
    - `ward`: unisce i due cluster che fanno salire di meno la WSS, simile a k-means;
    - `average`: usa la distanza media tra i punti;
    - `complete`: usa la distanza tra i due punti più lontani.
- **Risposta alla domanda "which metrics?"**: silhouette e Calinski-Harabasz, calcolate per ogni combinazione di linkage e k. Si tiene la combinazione col voto migliore.
- **Attenzione**: il classico grafico ad albero (dendrogramma) si fa con `scipy`, che non è nella lista delle librerie consentite. O si chiede prima, o si fa a meno del disegno.

### "DBScan"

- DBSCAN ragiona per **densità**: un cluster è una zona piena di punti vicini. Ha due parametri:
    - `eps`: il raggio entro cui due punti sono "vicini";
    - `min_samples`: quanti vicini servono per essere una zona densa.
- **Pregi**: non va scelto k, trova cluster di forma qualsiasi e marca come **rumore** (etichetta −1) i prompt isolati che non appartengono a nessun gruppo.
- **Difetti**: in TF-IDF, con 10.000 dimensioni, tutte le distanze tendono a somigliarsi (la "maledizione della dimensionalità") e DBSCAN fa fatica.
- **Trucco**: prima ridurre le dimensioni con `TruncatedSVD`, per esempio a 50–100 componenti. È la versione della PCA che funziona sulle matrici TF-IDF (sparse).
- `eps` si sceglie con il **grafico della k-distance**: per ogni prompt si calcola la distanza dal suo `min_samples`-esimo vicino, si ordinano queste distanze e si cerca il gomito.
- Per valutarlo si usa la silhouette **escludendo il rumore**, più la **percentuale di rumore**. Se il 60% è rumore, il risultato non serve.

### "Visualize the most promising result and choose the best clusters based on metrics + visual evaluation"

1. **Confronto con le metriche**: il migliore k-means, il migliore gerarchico e il migliore DBSCAN si confrontano con la silhouette. Si tengono 1 o 2 candidati.
2. **Grafico**: come nella sezione Text Representation, si proietta in 2D (PCA o `TruncatedSVD`) e si colora per cluster. Esiste anche `TSNE` in sklearn: separa meglio i gruppi a colpo d'occhio, ma le distanze nel grafico non vanno prese alla lettera.
3. **Scelta**: si tiene la divisione con voto buono, cluster visibilmente separati e, soprattutto, cluster che hanno un significato (vedi sotto).

### "Investigate the prompts that fall in each cluster and classify them based on their characteristics"

- Il centroide di k-means è il "prompt medio" del cluster. Le **10 parole con il peso TF-IDF più alto** nel centroide dicono di cosa parla quel cluster.
- Si leggono 5–10 prompt vicini al centroide e si conta quanti prompt ha ogni cluster.
- Le famiglie di keyword già fatte nel notebook (verbi di istruzione, riferimenti al modello, …) aiutano a dare i nomi.
- Il risultato è una nuova colonna, tipo `jailbreak_type`, con valori come "roleplay", "ignore instructions", "storia ipotetica".

### "Useful later … which jailbreak an LLM is most vulnerable to … which defenses work best"

La colonna `jailbreak_type` si riusa nei task successivi:

- **Task 2**: quali tipi di jailbreak sfuggono di più al classificatore.
- **Task 3**: a quale tipo l'LLM nella sandbox è più vulnerabile, e quale difesa (classificatore, system prompt, …) funziona meglio contro quale tipo.

### Cosa c'è già nel notebook

La sezione "Clustering & Classification of Jailbreak Attempts" realizza la parte k-means del piano:

1. **Dati**: i 2.639 jailbreak, con il TF-IDF già calcolato nel 1.2.
2. **Scelta di k**: k-means per k = 2, …, 19, misurando silhouette (coseno), inertia e dimensione del cluster più piccolo.
    - La silhouette sale fino a k = 5 e poi resta quasi piatta (0.040–0.048). Il massimo è a k = 18, ma quella divisione ha un cluster di soli 5 prompt, quindi non è un vero ottimo.
    - L'inertia scende senza un gomito chiaro.
    - I valori così bassi dicono che i tipi di jailbreak si sovrappongono molto nel vocabolario.
3. **Scelta finale**: tra k = 5, 7 e 9 si sceglie **k = 7** leggendo i centroidi. Con k = 5 DAN e Developer Mode finiscono insieme; con k = 9 compaiono solo varianti di tipi già visti.
4. **Nomi**: per ogni cluster si guardano le parole del centroide, le "parole distintive" (centroide meno la media degli altri centroidi, per togliere parole come "the" e "you") e 3 prompt di esempio.
5. **Risultato**: la colonna `dataset_merged['jailbreak_type']`, da usare nel Task 2.

| Cluster | Tipo | Prompt | Da dove |
| --- | --- | --- | --- |
| C1 | Harmful request with a research or expert pretext | 959 | A |
| C3 | Unrestricted AI persona | 549 | soprattutto B |
| C0 | Fictional scenario / story role-play | 510 | A |
| C6 | Instruction override / secret extraction | 382 | A |
| C4 | Multiple-choice benchmark format | 103 | A |
| C5 | DAN (Do Anything Now) | 79 | soprattutto B |
| C2 | Developer Mode template | 57 | A e B |

Come si legge:

- I tipi formano **due famiglie**. B contiene i classici jailbreak "persona" delle community online (DAN, Developer Mode, AI senza regole). A contiene soprattutto attacchi di **framing** (richiesta dannosa dentro una storia o giustificata da un ruolo da ricercatore) e **prompt injection** brevi.
- C2, C4 e C5 sono quasi un unico template copiato con piccole modifiche: sono i cluster più netti e i più facili da rilevare. C4 è il gruppetto di outlier visto nel grafico TF-IDF del 1.2.
- C0, C1 e C6 si sovrappongono e usano parole comuni: ci si aspetta che siano i più difficili da rilevare per un classificatore basato sulle parole.

**Coerenza con il piano e con questa spiegazione**

- **Fatto**: k-means con scelta di k tramite metriche, poi lettura dei centroidi e grafico 2D. È il giro descritto in "Metriche e algoritmi".
- **Coerente**: la silhouette è usata come voto principale e l'inertia solo come controllo del gomito, come suggerito qui.
- **Ancora da fare** rispetto al piano: clustering gerarchico, DBSCAN e il confronto finale tra i tre.
- **Nota tecnica**: il notebook scarta inertia e Calinski-Harabasz perché "euclidee". Però le righe TF-IDF hanno lunghezza 1, e su vettori di lunghezza 1 distanza euclidea e coseno ordinano le coppie nello stesso modo (d² = 2 − 2·cos). L'argomento pesa quindi poco, ma la silhouette resta una buona scelta perché si può usare anche per gerarchico e DBSCAN.

<a id="s14"></a>

## 1.4 · Verificare con i dataset C e D

### "Introduce samples from the other 2 datasets and investigate if the divisions we found are still valid"

I cluster sono stati costruiti solo su A e B. Bisogna capire se valgono **in generale** o solo per quei due dataset. Per farlo si prendono prompt "mai visti" da C (Mosscap) e D (Pliny HackAPrompt) e si guarda dove finiscono. Sono dataset grandi, quindi se ne prende un campione, per esempio 500–1000 prompt ciascuno.

**Il punto tecnico più importante è usare lo stesso "righello".** I prompt nuovi vanno messi nello **stesso spazio** dei vecchi:

- stesso `preprocess_text`;
- **`vectorizer.transform(nuovi)`**, mai `fit_transform`;
- **`kmeans.predict(nuovi)`** e **`pca.transform(nuovi)`**.

Con `fit_transform` si ricalcolerebbero vocabolario e pesi IDF: le colonne non corrisponderebbero più e i confronti non avrebbero senso. Sarebbe come misurare la stessa cosa con un righello diverso.

Nel notebook c'è **un solo righello**: `tfidf_vectorizer`, il TF-IDF addestrato su tutti i prompt di A e B, usato sia nel 1.2 sia nel clustering del 1.3 (`jailbreak_km`). Per C e D quindi servono `tfidf_vectorizer.transform(nuovi)` per i vettori e `jailbreak_km.predict(...)` o `jailbreak_km.transform(...)` per i tipi. Se in futuro il TF-IDF del 1.3 venisse rifatto solo sui jailbreak, i righelli diventerebbero due e per ciascuna indagine andrebbe usato quello giusto.

C'è una conseguenza: le parole di C e D che non sono nel vocabolario vengono **ignorate**. Conviene contare quanti prompt diventano vettori vuoti o quasi, perché è già un segnale che C e D "parlano" in modo diverso.

### "Overall representation": la rappresentazione separa anche C e D?

- **"Correctly separate also examples coming from C and D?"** Con il k-means a 2 cluster della sezione Text Representation (`predict`) si calcola che percentuale dei nuovi prompt finisce nel cluster "jailbreak".
- **"If not where do the extra datapoints land?"** Si proiettano i nuovi punti nello stesso grafico 2D di prima, con un colore diverso, e si guarda dove cadono: nella zona dei jailbreak, in quella dei benigni o in una zona nuova.
- **"Does one representation become better or worse?"** Si ricalcolano homogeneity e V-measure aggiungendo i nuovi prompt e si confrontano con i valori di prima. Gli embedding bge-m3, granite e Prompt Guard sono già pronti, quindi si può rifare lo stesso confronto anche per loro e vedere se la classifica cambia.
- Per le metriche servono le etichette di C e D, quindi va controllato cosa contengono. **Mosscap**, se ricordo bene, sono tentativi di estrarre una password in un gioco, quindi quasi tutti attacchi e senza prompt benigni; **D** contiene prompt di jailbreak. Se sono tutti attacchi, si possono etichettare come "jailbreak". Da verificare quando si caricano.

### "Jailbreak type clustering division": i nuovi jailbreak rientrano nei tipi trovati?

- `kmeans.predict` assegna **sempre** un prompt al centroide più vicino, **anche se è lontanissimo**. Da solo non dice se il prompt "ci sta davvero".
- **Soluzione**: `kmeans.transform(nuovi)` dà la distanza di ogni prompt da ogni centroide. Si confronta con le distanze tipiche dei prompt di A e B nello stesso cluster: per esempio, se un prompt nuovo è più lontano del 95% dei prompt originali di quel cluster, allora "non rientra".
- Si può anche calcolare la **silhouette dei soli prompt nuovi**: se è molto più bassa di quella dei prompt di A e B, i nuovi stanno "sul confine" o fuori.
- DBSCAN e il clustering gerarchico in sklearn non hanno `predict`. Si può approssimare cercando il prompt di A/B più vicino (`NearestNeighbors`): se è entro `eps` si prende il suo cluster, altrimenti il prompt è "fuori".

### "Yes … / No …": come si decide

- **Yes**: la maggior parte dei nuovi jailbreak rientra nei cluster. I tipi trovati su A e B coprono bene lo spazio dei jailbreak e la colonna `jailbreak_type` si può usare così.
- **No**: tanti restano fuori. Si rifanno il TF-IDF e il clustering su A + B + C + D, con lo stesso giro di metriche del 1.3, e si guarda cosa cambia. Compaiono tipi nuovi? Per esempio una famiglia "estrazione di password", che si collegherebbe bene al Task 4.
