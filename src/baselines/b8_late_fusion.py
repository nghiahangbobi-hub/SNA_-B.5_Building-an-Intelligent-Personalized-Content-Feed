"""Mean MiniLM history embedding scored with an unnormalized dot product."""


def late_fusion(store, history_size):
    def score(row):
        history = [store.indices[item] for item in row.history_ids if item in store.indices]
        if not history:
            return [0.0] * len(row.candidate_ids)
        profile = store.vectors[history[-history_size:]].mean(axis=0)
        return [
            float(store.vectors[store.indices[item]] @ profile) if item in store.indices else 0.0
            for item in row.candidate_ids
        ]

    return score
