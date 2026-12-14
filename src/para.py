"""
PARA: Position-Aware Retrieval.

LLMs often miss information in the middle of a long document.
PARA gives a small extra score to chunks near the middle.

    Step 1: split the document into chunks
    Step 2: give every chunk a score
    Step 3: check the best chunks again with a more accurate model
    Step 4: join the winning chunks into one text for the LLM
"""

import math
import re

from sentence_transformers import SentenceTransformer, CrossEncoder


# ----------------------------------------------------------------------
# A chunk is one small piece of the document
# ----------------------------------------------------------------------

class TextChunk:
    def __init__(self, content, doc_id, position):
        self.content = content    # the text
        self.doc_id = doc_id      # a name, like "chunk_0"
        self.position = position  # 0.0 = start of document, 1.0 = end


# ----------------------------------------------------------------------
# The two models (loaded only the first time we need them)
# ----------------------------------------------------------------------

embedding_model = None
reranker_model = None


def get_embedding_model():
    """This model turns text into numbers, so we can compare meanings."""
    global embedding_model
    if embedding_model is None:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return embedding_model


def get_reranker_model():
    """This model reads the question and a chunk together. Slower but more accurate."""
    global reranker_model
    if reranker_model is None:
        reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return reranker_model


def embed(texts):
    model = get_embedding_model()
    return model.encode(texts, normalize_embeddings=True)


def similarity(a, b):
    """How close two embeddings are in meaning. Higher = closer."""
    return float(a @ b)


# ----------------------------------------------------------------------
# Step 1: split the document into chunks
# ----------------------------------------------------------------------

# The embedding model can only read a short text, so chunks must stay small.
MAX_WORDS = 180
MIN_WORDS = 80


def split_into_paragraphs(text):
    paragraphs = []

    # A new paragraph starts after a blank line, or a new line with a capital letter
    for paragraph in re.split(r"\n\s*\n|\n(?=[A-Z])", text):
        words = paragraph.split()

        # Cut very long paragraphs into smaller pieces
        for start in range(0, len(words), MAX_WORDS):
            piece = words[start:start + MAX_WORDS]
            paragraphs.append(" ".join(piece))

    return paragraphs


def semantic_chunk_text(text):
    """Join paragraphs that talk about the same topic."""
    paragraphs = split_into_paragraphs(text)
    if len(paragraphs) == 0:
        return []

    embeddings = embed(paragraphs)

    groups = []
    current_group = paragraphs[0]

    for i in range(1, len(paragraphs)):
        current_size = len(current_group.split())
        next_size = len(paragraphs[i].split())

        too_big = current_size + next_size > MAX_WORDS
        new_topic = similarity(embeddings[i - 1], embeddings[i]) < 0.5

        if too_big or (new_topic and current_size >= MIN_WORDS):
            groups.append(current_group)          # save the finished chunk
            current_group = paragraphs[i]         # start a new one
        else:
            current_group = current_group + "\n\n" + paragraphs[i]

    groups.append(current_group)                  # save the last chunk

    # Now record where each chunk sits in the document
    total_words = len(text.split())
    words_before = 0
    chunks = []

    for number, content in enumerate(groups):
        position = words_before / total_words
        chunks.append(TextChunk(content, "chunk_" + str(number), position))
        words_before = words_before + len(content.split())

    return chunks


# ----------------------------------------------------------------------
# Steps 2, 3 and 4: score, rerank and build the context
# ----------------------------------------------------------------------

def get_score(item):
    """Used for sorting. Each item is a dictionary with a "score"."""
    return item["score"]


class PARARetriever:

    def score_chunks(self, question, chunks):
        """
        Step 2: score = 0.7 * similarity + 0.3 * position_bonus

        position_bonus = gamma * sin(pi * position)
        sin() is 0 at the start and end, and biggest in the middle.
        gamma is bigger for longer documents.
        """
        texts = []
        for chunk in chunks:
            texts.append(chunk.content)

        chunk_embeddings = embed(texts)
        question_embedding = embed([question])[0]
        gamma = 0.3 * math.log10(len(chunks))

        results = []
        for i in range(len(chunks)):
            meaning = similarity(chunk_embeddings[i], question_embedding)
            bonus = gamma * math.sin(math.pi * chunks[i].position)
            score = 0.7 * meaning + 0.3 * bonus

            results.append({"chunk": chunks[i], "score": score, "similarity": meaning})

        results.sort(key=get_score, reverse=True)  # best first
        return results

    def rerank(self, question, results):
        """Step 3: final score = 60% reranker + 40% score from step 2."""
        pairs = []
        for item in results:
            pairs.append((question, item["chunk"].content))

        reranker_scores = get_reranker_model().predict(pairs)

        # The reranker scores can be any size, so bring them between 0 and 1
        lowest = min(reranker_scores)
        highest = max(reranker_scores)

        for i in range(len(results)):
            if highest > lowest:
                relevance = (reranker_scores[i] - lowest) / (highest - lowest)
            else:
                relevance = 0.5

            results[i]["score"] = 0.6 * float(relevance) + 0.4 * results[i]["score"]

        results.sort(key=get_score, reverse=True)
        return results

    def build_para_context(self, question, chunks, top_k=10, **old_options):
        """
        Step 4: returns (text for the LLM, average similarity).

        old_options is not used. It is here so that the current
        process_pdf.py does not crash. We will remove it later.
        """
        if len(chunks) == 0:
            return "", 0.0

        results = self.score_chunks(question, chunks)
        candidates = results[:top_k * 2]                   # take twice as many
        best = self.rerank(question, candidates)[:top_k]   # then keep the best

        context = "QUESTION: " + question + "\n"
        total_similarity = 0.0

        for number, item in enumerate(best, start=1):
            percent = int(item["chunk"].position * 100)
            context += f"\n--- SECTION {number} (Position: {percent}%) ---\n"
            context += item["chunk"].content + "\n"
            total_similarity += item["similarity"]

        average_similarity = total_similarity / len(best)
        return context, average_similarity







# ### ++++++++ Flow - Chart ++++++++++++++++++++

# # first we hae to know what each function works 

# # _get_model(model_name)-----------
# #  Loads and caches the SentenceTransformer model used to create text embeddings.

# # _get_cross_encoder(model_name)------------
# #  Loads and caches the CrossEncoder model used to compare search queries directly with chunks.

# #====================================================================

# # semantic_chunk_text(...) ----------
# # it s main work is to devide the whole chunks into paragraphs and group them by their similarity 
# # by converting all paragraphs in to embedding , it compare embedding[i-1] with embedding[i] if they are similar keeps in same chunk otherwise seprate


# # multi_granularity_chunks(text, total_words) ---------
# # Generates chunks of text at three different sizes (sentences, paragraphs, and sections) at the same time
# # basically a dictionary -- results = {
# #                                      sentance : All sentances in paragraphs
# #                                      paragraphs : all para in pdf
# #                                      chunks : all 500 word size chunks in pdf }

# # PARARetriever.embed_texts(texts)---------
# #  Converts a list of text paragraphs/chunks into numeric vector embeddings.

# # PARARetriever.embed_query(query)--------
# #  Converts the user's search question into a numeric vector embedding.

# # PARARetriever.compute_semantic_scores(...) ---------
# # Calculates the raw similarity score between the user's query embedding and the chunks' embeddings.

# # PARARetriever.compute_adaptive_gamma(...)-----------
# #  Determines how strong the position-bias adjustment should be based on the total length of the document.

# # =================================================================

# # PARARetriever.compute_position_bias_correction(...) -----------
# # this function calculate the one paret of our scoring formula i.e beta * yamma * sin(pi * positon)

# # PARARetriever.score_chunks(...) -----------
# # Calculates the final PARA score for each chunk by combining semantic similarity and position-bias correction.

# # means these 2 classes are responsible for para scoring 

# # =================================================================


# # PARARetriever.cross_encoder_rerank(...) -----------
# # Uses a high-accuracy cross-encoder model to re-score and re-order the top candidate chunks.
# # it is in-built library which directly compares the query  with chunks 

# # PARARetriever.retrieve_top_k(...)--------------
# # it retrive the top k chunks on the basis of rankings whose score is more this score is calculated by the para and cross encoder combined

# # PARARetriever.retrieve_multi_granularity(...) --------------
# # Finds the best matching sentences, paragraphs, and sections for a query and filters out overlapping duplicates.
# # basically multi_granularity class return all pdf in three parts  it finds k best sentances , k best paras , k best chunks ok 
# # here best means those which are associated with user query

# # PARARetriever.build_para_context(...)------------------------

# #  Selects the top-scoring chunks, removes duplicates, and formats them into a clean prompt template for the LLM to read.




# ##  user uploads pdf ---->> [semantic_chunk_text] --->>> 

# ## {now we have something -> TestChunk(
#                         #             content=chunk_text,
#                         #             doc_id=f"chunk_{len(chunks)}",
#                         #             position=position,
#                         #             granularity="paragraph",
#                         #         )}

# ## now we have 2 classes simple scorer and multigranulity scorer 
# ## we use them to rank 
# ## for finding k-score -> we go for semantic_chunk_text->> score_chunks --->> cross_encoder(optional) --> find k important 
# ## for finding with mltigranulity -->> first to a class which forms three classes ->> multi_granularity_chunks -->> multi_granulity_scorer 

# ## then top k results are added to form and removed duplicate for getting results


