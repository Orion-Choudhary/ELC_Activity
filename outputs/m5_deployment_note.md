# Live deployment evaluation

- The Streamlit app (`app/streamlit_app.py`) supports three modes: single typed messages, held-out `test.csv` replay, and a curated 57-post Bluesky Jetstream social feed (`data/bluesky_demo_stream.csv`).
- Every mode calls the same `preprocess_text()` function and cached `models/emotion_pipeline.joblib` pipeline, keeping all five reference labels and 30 probabilities within 1e-6 of offline evaluation.
- Across 63 logged predictions (3 single, 30 test stream, 30 Bluesky stream), total preprocessing plus inference took a median of 4.34 ms and a mean of 4.62 ms (min 3.41 ms, p95 5.07 ms, max 17.16 ms on the first cold-start call when NLTK loads stopwords).
- Excluding that single cold start, the 62 warm predictions averaged 4.42 ms total (0.10 ms median preprocessing, 4.23 ms median inference, max 6.19 ms).
- Pure pipeline throughput reached 197.0 events/s on held-out test rows and 199.2 events/s on real Bluesky posts; during interactive dashboard replay, configurable 0.1 s intervals and Altair chart redraws govern visible frame rate.
- Repeating the same positive sentence twice returned `joy` at 98.15% both times (5.07 ms and 5.23 ms), confirming deterministic inference.
- Factual inputs such as "The meeting starts at 4 PM" still receive an emotion label (`sadness`, 34.83%) because `dair-ai/emotion` has no neutral class; the UI flags any prediction under 50% confidence (6 of 30 Bluesky posts triggered this warning).
- Main deployment challenges were handling cold-start NLTK loading latency, filtering unsafe live social posts before classroom replay, and preventing Streamlit reruns from reloading the serialized model on every event.
