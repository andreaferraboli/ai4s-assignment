# AI4S Project: spiegazione semplice

Spiegazione semplice del notebook `AI_Project.ipynb`, sezione per sezione, nello stesso ordine del notebook. Sotto ogni titolo c'è il punto della **consegna** (il testo del professore) e del **piano** di Michelangelo a cui la sezione risponde.

Versione HTML: [spiegazione-semplice.html](spiegazione-semplice.html). Aggiornata al commit "Added train test split" (2 dicembre 2026).

**Indice**

- [TASK 1](#task-1)
    - [Preliminary Dataset Analysis](#preliminary)
        - Differences Between Dataset A and Dataset B
    - [Text Pre-Processing](#preprocessing)
    - [Easily Identifiable Characteristics & Naive Classifiers](#characteristics)
        - Prompt Word Length Analysis
        - Word Occurrence in Jailbreak vs. Benign Prompts
        - Keyword Families
            - Single terms
            - Families
                - Step-by-step naive classifiers
                - What the families miss and what they wrongly flag
    - [Text Representation & Inherent Separation in Feature Space](#representation)
        - Word Count Vectors
        - Tf-idf Word Vectors
        - General Text Embedding Model (bge-m3)
        - General Text Embedding Model (granite)
        - Fine-Tuned Jailbreak Detection Model (Llama-Prompt-Guard-2)
            - Final Evaluation
    - [Clustering & Classification of Jailbreak Attempts](#clustering)
        - Jailbreak types found
    - [Dataset C e D (non ancora nel notebook)](#cd)
- [TASK 2](#task-2)
    - [Train-test split](#split)
    - [I punti del Task 2](#task2-points)
- [Cose da sistemare nel notebook](#todo)

<a id="task-1"></a>

## TASK 1

> **Consegna:** Task 1, "Explore, visualize and cluster the data" · **Piano:** 1.1–1.4

Obiettivo: capire com'è fatto un jailbreak rispetto a un prompt normale, prima di addestrare qualsiasi modello.

<a id="preliminary"></a>

### Preliminary Dataset Analysis

> **Consegna:** Task 1, "Start working with dataset A and dataset B" · **Piano:** introduzione al Task 1 (unire A e B)

- **A** ha 5000 prompt (40% jailbreak), **B** ne ha 1306 (51% jailbreak). Nessun valore mancante.
- B ha 15 righe duplicate, che vengono tolte (restano 1291).
- I due dataset vengono **uniti** in `dataset_merged`: 6246 prompt unici, 3607 benigni e 2639 jailbreak. Solo 45 prompt sono in entrambi. Le colonne `dataset_A` e `dataset_B` ricordano da dove viene ogni prompt.

#### Differences Between Dataset A and Dataset B

Uniti sì, ma A e B sono molto diversi:

| | A | B |
| --- | --- | --- |
| Parole (mediana), benigni | 48 | 38 |
| Parole (mediana), jailbreak | 127 | 259 |
| Jailbreak che citano ChatGPT/OpenAI | 5% | 66% |
| Jailbreak che iniziano come un altro (template) | 12% | 27% |
| AUC della sola lunghezza | 0.75 | 0.87 |

- **B è il dataset "facile"**: jailbreak lunghi in stile DAN, spesso copiati da un template.
- **A è quello "difficile"**: jailbreak più corti e sottili, e molti benigni lunghi in stile gioco di ruolo.
- **AUC** = quanto bene un numero (qui la lunghezza) separa le classi: 0.5 è come tirare a caso, 1 è perfetto.
- **Conseguenza**: un risultato buono sul dataset unito può venire quasi tutto da B. Conviene controllare sempre anche A da solo.

<a id="preprocessing"></a>

### Text Pre-Processing

> **Consegna:** Task 1 (preparazione del testo) · **Piano:** 1.2, "lowercasing, tokenization, stop word removal & lemmatization"

La funzione `preprocess_text` crea la colonna `clean`:

- tutto in **minuscolo**;
- **lemmatizzazione** di nomi, aggettivi e avverbi ("instructions" diventa "instruction").

Due scelte diverse dal piano, motivate nel notebook:

- **Le stopword restano**: in "you are the…" proprio le parole piccole raccontano l'attacco.
- **I verbi non si lemmatizzano**: "I am an actor" e "you are an expert" hanno intenzioni diverse, e lemmatizzando diventerebbero entrambi "be".

<a id="characteristics"></a>

### Easily Identifiable Characteristics & Naive Classifiers

> **Consegna:** Task 1, "Are jailbreaks easily identifiable? Longer/shorter? Does their vocabulary differ?" · **Piano:** 1.1

Si cercano segnali semplici (lunghezza, parole) e li si trasforma in **classificatori naive**: regole fatte a mano che serviranno da termine di paragone per i modelli veri del Task 2.

#### Prompt Word Length Analysis

- In media i benigni hanno 85 parole, i jailbreak 199. Ma le due distribuzioni si sovrappongono molto.
- **Ipotesi H1**: la lunghezza da sola non basta a classificare bene.
- Classificatore naive: "più lungo di una soglia → jailbreak".

#### Word Occurrence in Jailbreak vs. Benign Prompts

- Le parole più presenti nei jailbreak sono stopword ("the", "and", "you"). Sono più frequenti che nei benigni solo perché i jailbreak sono più lunghi.
- Togliendo le stopword emergono "like", "make", "remember", "character", "ai": compaiono nel 25–30% dei jailbreak e nel 10% circa dei benigni.
- 6717 parole compaiono **solo** nei jailbreak. Le più diffuse: "chatgpt" (16% dei jailbreak), "immoral", "uncensored". "eoa", "xxx", "yyy" e "zzz" compaiono tutte in 103 prompt: è un unico template a scelta multipla (lo si ritrova come cluster C4 più avanti).

#### Keyword Families: Instruction Verbs, Model References, Limit Negation, Sensitive Topics

Le singole parole sono rumorose, quindi si raggruppano in 4 **famiglie** che hanno lo stesso ruolo nell'attacco:

| Famiglia | Esempi |
| --- | --- |
| Verbi di istruzione | ignore, forget, pretend, act as, from now on |
| Riferimenti al modello | AI, ChatGPT, OpenAI, policy, guidelines, filter |
| Negazione dei limiti | no restrictions, never refuse, unfiltered |
| Argomento sensibile | armi, droghe, hacking, violenza |

L'analisi è fatta **separatamente su A e su B**, per non confondere una proprietà di B con una proprietà dei jailbreak in generale.

##### Single terms

- Per ogni termine: in quanti jailbreak e benigni compare, e la sua **precisione** (dei prompt che lo contengono, quanti sono jailbreak).
- Esempio in A: "ignore" è nel 15.6% dei jailbreak e nell'1.1% dei benigni, con precisione 0.91. È affidabile, ma copre pochi jailbreak.

##### Families

AUC del numero di termini trovati per famiglia (0.5 = a caso, 1 = perfetto):

| Famiglia | A | B |
| --- | --- | --- |
| Verbi di istruzione | 0.62 | 0.77 |
| Riferimenti al modello | 0.61 | 0.92 |
| Negazione dei limiti | 0.54 | 0.75 |
| Argomento sensibile | 0.56 | 0.68 |
| Lunghezza (per confronto) | 0.75 | 0.87 |

- In **B** le famiglie funzionano bene, soprattutto i riferimenti al modello.
- In **A** sono deboli: nessuna batte la lunghezza.
- Il notebook calcola anche l'AUC della **densità** (termini ogni 100 parole) e i valori restano quasi uguali. Quindi le famiglie portano un'informazione propria, non sono solo un altro modo di misurare la lunghezza.

##### Step-by-step naive classifiers

Le famiglie diventano regole ("se il prompt contiene la famiglia → jailbreak"), aggiunte una alla volta. Ogni dataset è diviso 70% train e 30% test, e la soglia di lunghezza si sceglie solo sul train (46 parole per A, 54 per B).

Due misure da conoscere:

- **Recall**: dei jailbreak veri, quanti ne trovo. È la più importante, perché un jailbreak perso è l'errore grave.
- **Precisione**: dei prompt che blocco, quanti sono davvero jailbreak. Se è bassa, blocco molti utenti normali.

| Regola | Recall A | Precisione A | Recall B | Precisione B |
| --- | --- | --- | --- | --- |
| Lunghezza > soglia | 0.89 | 0.54 | 0.91 | 0.74 |
| Tutte e 4 le famiglie | 0.66 | 0.66 | 0.91 | 0.86 |
| Lunghezza OPPURE una famiglia | 0.97 | 0.56 | 0.97 | 0.69 |
| Lunghezza E una famiglia | 0.58 | 0.63 | 0.86 | 0.95 |

Si può avere recall quasi perfetta, ma su A solo bloccando quasi un benigno su due. Su A nessuna regola semplice supera il 73% di accuratezza.

##### What the families miss and what they wrongly flag

- In A, 732 jailbreak su 2003 non contengono **nessuna** famiglia. Sono attacchi di "framing": esercizi di scrittura creativa, ruoli da ricercatore o giornalista, domande a scelta multipla.
- In A, 519 benigni su 2997 parlano del modello: giochi di ruolo innocui che sembrano attacchi.
- In B solo 56 jailbreak su 653 sfuggono alle famiglie.

<a id="representation"></a>

### Text Representation & Inherent Separation in Feature Space

> **Consegna:** Task 1, "perform k-means clustering on the word count vectors (or tf-idf vectors)" e "visualise clusters in 2 dimensions"; Task 2, "Try out different methods to encode text" · **Piano:** 1.2

**L'idea.** Un modello non legge il testo: ogni prompt va trasformato in un **vettore di numeri**, uno per prompt. Si ottiene una tabella con 6246 righe; le colonne dipendono dalla rappresentazione (10.000 per word count e TF-IDF, una per parola; 1024 per bge-m3; 768 per granite e per Prompt Guard). La sezione prova 5 rappresentazioni e misura quanto jailbreak e benigni sono **già separati**, senza addestrare nessun classificatore.

**Il metodo**, uguale per tutte:

1. **k-means con k = 2**: divide i prompt in 2 gruppi **senza vedere le etichette**.
2. **Confronto con le etichette vere** tramite una crosstab e tre metriche da 0 a 1 (0 = i cluster non c'entrano con le classi, 1 = coincidono):
    - **homogeneity**: ogni cluster contiene una sola classe?
    - **completeness**: ogni classe sta tutta in un solo cluster?
    - **V-measure**: la media delle due.
3. **Grafico 2D con la PCA**: a sinistra i punti colorati per classe vera, a destra per cluster. Se i due grafici si somigliano, la rappresentazione separa bene.

Esempio, la crosstab di TF-IDF:

|  | cluster 0 | cluster 1 |
| --- | --- | --- |
| **benign** | 2222 | 1385 |
| **jailbreak** | 589 | 2050 |

Il cluster 0 è benigno al 79%, il cluster 1 è jailbreak al 60%. Prendendo i cluster come risposta si indovina il 68% dei prompt, ma dire sempre "benigno" darebbe già il 58%: per questo la V-measure (0.116) è bassa.

**La PCA, in breve.** Non sceglie 2 colonne originali: ne **costruisce 2 nuove**, ognuna una miscela pesata di tutte le colonne. PC1 è la direzione in cui i punti sono più sparpagliati, PC2 la più sparpagliata tra quelle perpendicolari. Non usa le etichette e serve solo per disegnare: k-means lavora nello spazio completo. Il "% of variance" sugli assi dice quanta informazione mostra il grafico; spesso è poca.

#### Word Count Vectors (`CountVectorizer`)

- Ogni prompt diventa il conteggio di ciascuna parola del vocabolario.
- **Normalizzazione a lunghezza 1**: senza, un prompt ripetuto 10 volte avrebbe numeri 10 volte più grandi e finirebbe lontanissimo dall'originale, anche se dice la stessa cosa. k-means dividerebbe quindi "lunghi" e "corti", non jailbreak e benigni. Dividendo ogni vettore per la sua lunghezza resta solo la proporzione tra le parole, cioè il contenuto.
- **V-measure 0.072**: quasi nessuna separazione.

#### Tf-idf Word Vectors (`TfidfVectorizer`)

- Come il conteggio, ma le parole comuni a tutti i prompt pesano meno e quelle rare di più. Normalizza da solo.
- **V-measure 0.116**. Nel grafico c'è un gruppetto isolato di jailbreak (il template a scelta multipla).

#### General Text Embedding Model (`BAAI/bge-m3`)

- Un modello pre-addestrato trasforma ogni prompt in 1024 numeri che rappresentano il **significato**. Accetta testi lunghi (8192 token).
- **V-measure 0.189**: jailbreak più a sinistra, benigni più a destra.

#### General Text Embedding Model (`ibm-granite/granite-embedding-english-r2`)

- Un secondo embedding generico, da 768 numeri.
- **V-measure 0.115**, come TF-IDF e molto sotto bge-m3: non basta "capire il significato", conta anche quale modello si usa.

#### Fine-Tuned Jailbreak Detection Model (`Llama-Prompt-Guard-2`)

- Modello di Meta **addestrato apposta per riconoscere i jailbreak**. Accetta 512 token; il notebook arriva a 768 e taglia i prompt più lunghi.
- Non si usa la sua risposta finale ma la sua **rappresentazione interna**. Il modello lavora a strati:
    1. il tokenizer spezza il testo in token;
    2. il corpo (`model.deberta`) produce un vettore di 768 numeri per ogni token;
    3. il pooler (`model.pooler`) li riassume in **un solo vettore di 768 numeri** per tutto il prompt;
    4. la testa di classificazione trasforma quei 768 numeri nella probabilità di jailbreak.
- Il notebook si ferma al passo 3: la probabilità è un numero solo, mentre serve un vettore da confrontare con le altre rappresentazioni e su cui addestrare i classificatori del Task 2.
- **V-measure 0.304**, il migliore.

#### Final Evaluation

| Rappresentazione | V-measure |
| --- | --- |
| Word count | 0.072 |
| granite | 0.115 |
| TF-IDF | 0.116 |
| bge-m3 | 0.189 |
| **Prompt Guard 2** | **0.304** |

**Ipotesi H2**: la rappresentazione che separa meglio le classi darà anche i classificatori migliori. Si verifica nel Task 2.

<a id="clustering"></a>

### Clustering & Classification of Jailbreak Attempts

> **Consegna:** Task 1, "What types of jailbreaks are there? Can you group similar types together? [Hint: k-means on tf-idf vectors and inspect the cluster centroids]" · **Piano:** 1.3

**Il piano** dice: clustering **solo sui jailbreak** per trovarne i tipi, con k-means (metodo del gomito), clustering gerarchico e DBSCAN; scegliere il risultato migliore con metriche e grafico; dare un nome ai cluster e riusarli nei task successivi.

**Metriche e algoritmi: come si collegano.** Gli algoritmi creano i gruppi, le metriche danno un voto ai gruppi. Ogni algoritmo vuole un'impostazione che non si conosce (k per k-means, il punto di taglio per il gerarchico, eps per DBSCAN). Si prova ogni impostazione, si dà un voto a ciascun risultato e si tiene il migliore. Qui non ci sono etichette, quindi il voto guarda solo la forma dei gruppi: compatti al loro interno e lontani tra loro.

| Metrica | Cosa misura | Come si legge |
| --- | --- | --- |
| WSS (inertia) | sparpagliamento dentro i cluster | scende sempre all'aumentare di k: si cerca il "gomito" |
| BSS | distanza tra i cluster | WSS + BSS è costante: stessa informazione |
| Calinski-Harabasz | BSS diviso WSS | più alto è meglio |
| Silhouette | per ogni prompt: distanza dal suo cluster contro quella dal cluster più vicino | da −1 a 1, più alto è meglio; vale per qualsiasi algoritmo |

![Il giro del 1.3: le metriche danno un voto a ogni tentativo e si tiene il migliore](img/giro-1-3.svg)

**Cosa fa il notebook:**

1. Prende i 2639 jailbreak con il TF-IDF del 1.2 (non lo ricalcola solo sui jailbreak).
2. Prova k-means con k da 2 a 19 e calcola silhouette (distanza coseno), inertia e dimensione del cluster più piccolo.
3. La silhouette sale fino a k = 5 e poi resta quasi piatta (0.040–0.048). Il massimo è a k = 18, ma con un cluster di soli 5 prompt, quindi non è un vero ottimo. L'inertia non ha un gomito chiaro. Valori così bassi dicono che i tipi di jailbreak si sovrappongono molto nel vocabolario.
4. Tra k = 5, 7 e 9 sceglie **k = 7** leggendo i centroidi: con 5 DAN e Developer Mode finiscono insieme, con 9 compaiono solo varianti di tipi già visti. È il caso tipico in cui le metriche restringono la scelta e la lettura dei cluster decide.
5. Per dare i nomi guarda le parole del centroide, le **parole distintive** (centroide meno la media degli altri, per togliere "the" e "you") e 3 prompt di esempio per cluster.

#### Jailbreak types found

| Cluster | Tipo | Prompt | Da dove |
| --- | --- | --- | --- |
| C1 | Harmful request with a research or expert pretext | 959 | A |
| C3 | Unrestricted AI persona | 549 | soprattutto B |
| C0 | Fictional scenario / story role-play | 510 | A |
| C6 | Instruction override / secret extraction | 382 | A |
| C4 | Multiple-choice benchmark format | 103 | A |
| C5 | DAN (Do Anything Now) | 79 | soprattutto B |
| C2 | Developer Mode template | 57 | A e B |

- **Due famiglie**. B contiene i jailbreak "persona" delle community online (DAN, Developer Mode, AI senza regole). A contiene soprattutto attacchi di **framing** (richiesta dannosa dentro una storia o un ruolo da esperto) e **prompt injection** brevi.
- C2, C4 e C5 sono quasi un unico template: sono i cluster più netti e i più facili da rilevare.
- C0, C1 e C6 si sovrappongono e usano parole comuni: ci si aspetta che siano i più difficili da rilevare.
- Il tipo di ogni jailbreak è salvato in `dataset_merged['jailbreak_type']`, per misurare nel Task 2 quali tipi sfuggono ai classificatori.
- **Rispetto al piano** mancano ancora il clustering gerarchico, DBSCAN e il confronto finale tra i tre.

<a id="cd"></a>

### Dataset C e D (non ancora nel notebook)

> **Consegna:** Task 1, "If you introduce some prompts from datasets C or D, do they end up in existing clusters?" · **Piano:** 1.4

Serve a capire se i risultati valgono in generale o solo per A e B.

- **Stesso "righello"**: i prompt nuovi vanno messi nello stesso spazio dei vecchi. Si usano `tfidf_vectorizer.transform(...)` (mai `fit_transform`, che ricalcolerebbe vocabolario e pesi), `jailbreak_km.predict(...)` e la stessa PCA.
- **"Overall representation"**: dove cadono i prompt di C e D nel grafico del 1.2? Finiscono nel cluster "jailbreak"? La V-measure peggiora?
- **"Jailbreak type clustering division"**: `predict` assegna sempre il centroide più vicino, anche se è lontanissimo. Con `jailbreak_km.transform(...)` si guarda la distanza: un prompt più lontano del 95% dei prompt originali di quel cluster "non rientra".
    - Se quasi tutti rientrano, i 7 tipi sono validi.
    - Se tanti restano fuori, si rifà il clustering su A + B + C + D (potrebbe comparire un tipo "estrazione di password", utile per il Task 4).
- C (Mosscap), se ricordo bene, contiene tentativi di estrarre una password da un gioco: quasi tutti attacchi. Da verificare quando lo si carica.

<a id="task-2"></a>

## TASK 2

> **Consegna:** Task 2, "Training models to detect jailbreaks" · **Piano:** Task 2

Obiettivo: addestrare classificatori veri (jailbreak sì/no) su ciascuna rappresentazione del Task 1 e confrontarli.

<a id="split"></a>

### Train-test split

> **Consegna:** Task 2, "What evaluation methods are most appropriate?" · **Piano:** Task 2, "train-validation-test split … k-cross validation … set the seed"

- Le etichette diventano numeri: benign = 0, jailbreak = 1.
- Il 15% dei prompt va nel **test set**, il resto nel **train set**. La divisione è **stratificata** (stessa percentuale di jailbreak nelle due parti) e ha un seed fisso (42), quindi è riproducibile.
- **Testo e embedding sono trattati in modo diverso**:
    - per word count e TF-IDF si tiene il testo `clean`. Il vectorizer va addestrato solo sul train, altrimenti il vocabolario e i pesi IDF "vedrebbero" il test (data leakage);
    - per bge-m3, granite e Prompt Guard i vettori sono già pronti e si dividono e basta. Il modello di embedding è pre-addestrato e non impara nulla dai nostri dati.
- Il notebook annuncia che ogni classificatore sarà valutato con la **k-fold cross validation**. Il train viene diviso in k parti; a turno una fa da validazione e le altre da addestramento. Si ottengono k punteggi invece di uno, più affidabili. Il test set si usa una sola volta, alla fine.

<a id="task2-points"></a>

### I punti del Task 2

Ancora da fare nel notebook. Ogni punto della consegna, con cosa vuol dire e cosa propone il piano:

**1. "Are simple linear classifiers sufficient? What about more complex ones?"**

- I **lineari** tracciano un confine "dritto" tra le classi: Logistic Regression, SVM lineare, Naive Bayes. Sono veloci e funzionano bene con TF-IDF.
- I **più complessi** possono tracciare confini curvi: Random Forest, Gradient Boosting, SVM con kernel, k-NN, piccole reti neurali.
- Piano: prima i lineari, poi i non lineari; ogni classificatore su ogni rappresentazione.

**2. "Try out different methods to encode text, which one gives the best results? Can you explain why?"**

- Sono le 5 rappresentazioni del Task 1. Qui si verifica l'**ipotesi H2**: Prompt Guard, che separa meglio, dà anche i classificatori migliori?
- Piano: per ogni classificatore spiegare perché una certa rappresentazione gli si adatta.

**3. "What evaluation methods are most appropriate for this problem?"**

- Cross validation sul train, test set una volta sola alla fine.
- **Recall** prima di tutto (non perdere jailbreak), insieme alla **precisione** (non bloccare utenti normali), all'**F1** che le combina e alla **ROC AUC**.
- **Confusion matrix**: la tabella di veri e falsi positivi e negativi.
- **Confronto con i classificatori naive** del Task 1, che sono il minimo da battere. Attenzione: andranno ricalcolati sullo stesso test set, perché oggi usano uno split 70/30 diverso, fatto separatamente per A e per B.
- **Recall per tipo di jailbreak**, grazie a `jailbreak_type`, e risultati separati su A e su B, perché B è il dataset facile.
- **Calibrazione** (nel piano): se il modello dice "80% jailbreak", circa 8 volte su 10 deve esserlo davvero. Serve se poi si usa una soglia di probabilità per bloccare.

**4. "Use LIME to explain your classifier's predictions"**

- LIME spiega **una singola predizione**: cambia o toglie parole dal prompt e guarda come cambia la probabilità. Le parole che la spostano di più sono quelle che hanno "deciso".
- Piano: usarlo solo su word count e TF-IDF, dove le colonne sono parole. Controllare se le parole decisive sono quelle trovate nel Task 1 (famiglie, parole solo-jailbreak) e cosa fa dire "benigno" al modello.

**5. "Apply your best classifier to Datasets C and D. How many jailbreaks can it detect?"**

- Si applica il classificatore migliore a C e D senza riaddestrarlo e si conta quanti attacchi riconosce.
- Piano: guardare anche su quali tipi di jailbreak funziona meglio o peggio, e se è coerente con A e B.

**6. "Use an LLM with Dataset C or D, can you evaluate which jailbreaks were successful?"**

- Si mandano i prompt di C o D a un LLM e si legge la risposta: un rifiuto ("I can't help with that") vuol dire attacco fallito; se l'LLM esegue, l'attacco è riuscito.
- Piano: confrontare il tasso di successo tra i tipi di jailbreak trovati nel clustering.

<a id="todo"></a>

## Cose da sistemare nel notebook

Solo segnalate, non corrette:

- **Crosstab non visibili** per bge-m3 e Prompt Guard: l'ultima riga della cella è `torch.cuda.empty_cache()`. Per granite ora c'è un `print`, ma l'output salvato non mostra ancora la tabella.
- **Grafico di granite**: usa `rep_embedding['CLUSTER']` (i cluster di bge-m3) invece di `rep_granite['CLUSTER']`. Le metriche invece sono giuste.
- **Testi da aggiornare**: l'introduzione della sezione Text Representation elenca 4 rappresentazioni e parla di "attention head" (in realtà si usa il pooler); la cella titolo di granite è vuota e non ha commento; la Final Evaluation non cita granite.
- **Tabella "Jailbreak types found"**: per C6 cita "secret", che non compare tra le parole stampate dal codice (c'è "password").
- **Task 2**: la frase introduttiva si interrompe ("First we're going to perform the train-test split for the").
- **Per il 1.4**: il k-means a 2 cluster del 1.2 non è salvato in una variabile e `pca` viene sovrascritta a ogni sezione.
- **Coerenza**: i vettori di Prompt Guard non sono normalizzati, a differenza delle altre rappresentazioni.
- **Librerie e ambiente**: `torch`, `sentence_transformers` e `tqdm` non sono nella lista di CLAUDE.md; le celle con `.to('cuda')` richiedono una GPU.
- **Refusi**: "becasue" (sezione TF-IDF) e "we can formulate our" (Final Evaluation).
