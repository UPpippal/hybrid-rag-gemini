def retrieve_documents(query, vector_store, k=3):

    if vector_store is None:
        return []

    results = vector_store.similarity_search(query, k=k)

    return results