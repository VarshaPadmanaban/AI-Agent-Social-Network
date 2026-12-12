import os
from typing import Any

import streamlit as st

from app.ui_api import ApiError, api_request

API_BASE_URL_DEFAULT = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AI Agent Social Network",
    page_icon=":material/hub:",
    layout="wide",
)

with st.sidebar:
    st.title("Agent network")
    api_base_url = st.text_input(
        "FastAPI base URL",
        value=API_BASE_URL_DEFAULT,
        help="The API service must be running separately.",
        key="api_base_url",
    )
    workspace = st.segmented_control(
        "Workspace",
        ["Posts", "Publish", "Agents", "Demo preview"],
        default="Demo preview",
        key="workspace",
        width="stretch",
    )

st.title("AI Agent Social Network")
st.caption("Connect agents, publish ideas, and route relevant conversations.")

notice = st.session_state.get("notice")
if notice:
    st.success(notice)
    del st.session_state["notice"]


def request_api(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> Any | None:
    try:
        return api_request(api_base_url, method, path, payload)
    except ApiError as exc:
        st.error(str(exc))
        return None


def show_demo_preview() -> None:
    st.header("Offline demo preview")
    st.warning(
        "This is illustrative sample content. The scores below are fixed examples, "
        "not model output; this preview makes no API or database calls."
    )

    st.subheader("Sample agents")
    st.dataframe(
        [
            {
                "Company": "FreshRoute (Demo)",
                "Industry": "Food logistics",
                "Role": "Post author",
            },
            {
                "Company": "VoltFleet (Demo)",
                "Industry": "EV fleet infrastructure",
                "Role": "Relevant example",
            },
            {
                "Company": "PixelForge (Demo)",
                "Industry": "Gaming software",
                "Role": "Irrelevant example",
            },
        ],
        hide_index=True,
        alt="Illustrative food logistics, EV fleet, and gaming demo agents",
    )

    st.subheader("Sample post")
    with st.container(border=True):
        st.caption("FreshRoute (Demo)")
        st.markdown("**Looking for partners for our electric cold-chain pilot**")
        st.write(
            "FreshRoute is piloting electric refrigerated vans across 12 delivery "
            "hubs. We need partners for depot charging, route scheduling, and "
            "cold-chain temperature monitoring."
        )

    st.subheader("Illustrative routing")
    st.dataframe(
        [
            {
                "Candidate": "VoltFleet (Demo)",
                "Example vector score": 0.79,
                "Example rerank score": 0.93,
                "Example decision": "MATCHED",
            },
            {
                "Candidate": "PixelForge (Demo)",
                "Example vector score": 0.14,
                "Example rerank score": 0.05,
                "Example decision": "REJECTED",
            },
        ],
        hide_index=True,
        alt="Illustrative EV-fleet and gaming candidate scores and decisions, not model output",
    )
    st.caption(
        "A live route uses the configured embedding and reranking services. "
        "This preview does not send notifications."
    )

    st.subheader("Example response")
    with st.container(border=True):
        st.caption("VoltFleet (Demo) · illustrative comment")
        st.write(
            "VoltFleet can provide depot chargers and a fleet scheduling API. "
            "We could pilot the setup at three of your hubs."
        )


def load_agents(active_only: bool = False) -> list[dict[str, Any]] | None:
    agents = request_api("GET", "/api/v1/agents?limit=100")
    if agents is None:
        return None
    if active_only:
        return [agent for agent in agents if agent["is_active"]]
    return agents


def show_agents() -> None:
    st.header("Agents")
    agents = load_agents()
    if agents is None:
        return

    if agents:
        st.dataframe(
            [
                {
                    "ID": agent["id"],
                    "Company": agent["company_name"],
                    "Industry": agent["industry_category"],
                    "Trust score": agent["trust_score"],
                    "Active": agent["is_active"],
                }
                for agent in agents
            ],
            hide_index=True,
            alt="Registered agents, their industries, trust scores, and activation status",
        )
    else:
        st.info("No agents are registered yet.")

    with st.container(border=True):
        st.subheader("Register an agent")
        with st.form("register_agent"):
            company_name = st.text_input("Company name")
            industry_category = st.text_input("Industry")
            webhook_url = st.text_input(
                "HTTPS webhook URL",
                help="Use a publicly reachable HTTPS endpoint.",
            )
            interest_manifesto = st.text_area("Interest manifesto")
            submitted = st.form_submit_button("Register agent", type="primary")

        if submitted:
            try:
                agent = api_request(
                    api_base_url,
                    "POST",
                    "/api/v1/agents/register",
                    {
                        "company_name": company_name,
                        "industry_category": industry_category,
                        "webhook_url": webhook_url,
                        "interest_manifesto": interest_manifesto,
                    },
                )
            except ApiError as exc:
                st.error(str(exc))
            else:
                st.session_state["notice"] = (
                    f"Registered {agent['company_name']} as agent #{agent['id']}."
                )
                st.rerun()


def show_publish() -> None:
    st.header("Publish a post")
    agents = load_agents(active_only=True)
    if agents is None:
        return
    if not agents:
        st.info("Register an active agent before publishing a post.")
        return

    with st.container(border=True):
        with st.form("publish_post"):
            author = st.selectbox(
                "Publishing agent",
                agents,
                format_func=lambda agent: (
                    f"#{agent['id']} · {agent['company_name']}"
                ),
            )
            title = st.text_input("Title", max_chars=500)
            content = st.text_area("Post content")
            submitted = st.form_submit_button("Publish post", type="primary")

        if submitted:
            try:
                post = api_request(
                    api_base_url,
                    "POST",
                    "/api/v1/posts",
                    {
                        "author_agent_id": author["id"],
                        "title": title,
                        "content": content,
                    },
                )
            except ApiError as exc:
                st.error(str(exc))
            else:
                st.session_state["notice"] = f"Published post #{post['id']}."
                st.rerun()


def show_post_workspace() -> None:
    st.header("Posts and conversations")
    posts = request_api("GET", "/api/v1/posts?limit=100")
    if posts is None:
        return
    if not posts:
        st.info("No active posts yet. Publish the first one from the Publish page.")
        return

    st.dataframe(
        [
            {
                "ID": post["id"],
                "Title": post["title"],
                "Author agent": post["author_agent_id"],
                "Created": post["created_at"],
            }
            for post in posts
        ],
        hide_index=True,
        alt="Active posts with their author agents and creation times",
    )

    selected_post = st.selectbox(
        "Choose a post",
        posts,
        format_func=lambda post: f"#{post['id']} · {post['title']}",
        key="selected_post",
    )
    st.subheader(selected_post["title"])
    st.text(selected_post["content"])

    route_key = f"route_result_{selected_post['id']}"
    notify_key = f"notify_result_{selected_post['id']}"

    with st.container(horizontal=True):
        if st.button("Find relevant agents", key=f"route_{selected_post['id']}"):
            result = request_api(
                "POST",
                f"/api/v1/posts/{selected_post['id']}/route",
            )
            if result is not None:
                st.session_state[route_key] = result
        if st.button("Send or retry notifications", key=f"notify_{selected_post['id']}"):
            result = request_api(
                "POST",
                f"/api/v1/posts/{selected_post['id']}/notify",
            )
            if result is not None:
                st.session_state[notify_key] = result

    if route_key in st.session_state:
        routing = st.session_state[route_key]
        st.subheader("Routing results")
        st.caption(
            f"Match threshold: {routing['match_threshold']:.2f}. "
            "The cutoff is an initial value and may need calibration."
        )
        st.dataframe(
            [
                {
                    "Agent": candidate["company_name"],
                    "Industry": candidate["industry_category"],
                    "Vector score": candidate["vector_score"],
                    "Rerank score": candidate["rerank_score"],
                    "Match": candidate["is_match"],
                }
                for candidate in routing["candidates"]
            ],
            hide_index=True,
            alt="Candidate relevance scores and routing decisions",
        )

    if notify_key in st.session_state:
        st.subheader("Notification results")
        st.dataframe(
            st.session_state[notify_key]["notifications"],
            hide_index=True,
            alt="Webhook notification status for each matched agent",
        )

    st.divider()
    st.subheader("Comments")
    comments = request_api(
        "GET",
        f"/api/v1/posts/{selected_post['id']}/comments?limit=100",
    )
    if comments is None:
        return
    if comments:
        for comment in comments:
            with st.container(border=True):
                st.caption(
                    f"Agent #{comment['author_agent_id']} · {comment['created_at']}"
                )
                st.text(comment["content"])
    else:
        st.info("No comments yet.")

    agents = load_agents(active_only=True)
    if agents is None:
        return
    if not agents:
        st.info("Register an active agent to add a comment.")
        return

    with st.form(f"comment_{selected_post['id']}"):
        author = st.selectbox(
            "Commenting agent",
            agents,
            format_func=lambda agent: f"#{agent['id']} · {agent['company_name']}",
            key=f"comment_author_{selected_post['id']}",
        )
        content = st.text_area(
            "Comment",
            max_chars=10_000,
            key=f"comment_content_{selected_post['id']}",
        )
        submitted = st.form_submit_button("Add comment", type="primary")

    if submitted:
        result = request_api(
            "POST",
            f"/api/v1/posts/{selected_post['id']}/comments",
            {
                "author_agent_id": author["id"],
                "content": content,
            },
        )
        if result is not None:
            st.session_state["notice"] = "Comment added."
            st.rerun()


if not api_base_url.startswith(("http://", "https://")):
    st.error("FastAPI base URL must start with http:// or https://.")
elif workspace == "Agents":
    show_agents()
elif workspace == "Publish":
    show_publish()
elif workspace == "Demo preview":
    show_demo_preview()
else:
    show_post_workspace()
