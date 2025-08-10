import streamlit as st
from qa_local import answer

st.title("RAG over Snowflake")
q = st.text_input("Ask a question about the Snowflake data:")

if st.button("Ask") and q:
    with st.spinner("Retrieving..."):
        res = answer(q)
    st.subheader("Answer")
    st.write(res["answer"]) 

    st.subheader("Sources (top hits)")
    for s in res["sources"]:
        st.write(s)
