import gradio as gr
import os
import json
import time
from typing import List, Dict, Optional, Tuple
import logging
from dotenv import load_dotenv

load_dotenv()  # loads .env file from project root if it exists

# Import the existing app components
from app.models import ResearchGoal, ContextMemory
from app.agents import SupervisorAgent
from app.utils import logger, is_huggingface_space, get_deployment_environment, filter_free_models, get_provider_models, call_llm
from app.tools.arxiv_search import ArxivSearchTool
import requests

# Global state for the Gradio app
global_context = ContextMemory()
supervisor = SupervisorAgent()
current_research_goal: Optional[ResearchGoal] = None
available_models: List[str] = []

# Configure logging for Gradio
logging.basicConfig(level=logging.INFO)

def fetch_available_models():
    """Fetch available models from OpenRouter with environment-based filtering."""
    global available_models
    
    # Detect deployment environment
    deployment_env = get_deployment_environment()
    is_hf_spaces = is_huggingface_space()
    
    logger.info(f"Detected deployment environment: {deployment_env}")
    logger.info(f"Is Hugging Face Spaces: {is_hf_spaces}")
    
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=10)
        response.raise_for_status()
        models_data = response.json().get("data", [])
        
        # Extract all model IDs
        all_models = sorted([model.get("id") for model in models_data if model.get("id")])
        
        # Create filtered free models list
        free_models = filter_free_models(all_models)
        
        # Apply filtering based on environment
        if is_hf_spaces:
            # Use only free models for Hugging Face Spaces
            available_models = free_models
            logger.info(f"Hugging Face Spaces: Filtered to {len(available_models)} free models")
        else:
            # Use all models in local/development environment
            available_models = all_models
            logger.info(f"Local/Development: Using all {len(available_models)} models")
            
    except Exception as e:
        logger.error(f"Failed to fetch models from OpenRouter: {e}")
        # Fallback to safe defaults
        if is_hf_spaces:
            # Use a known free model as fallback
            available_models = ["google/gemini-2.0-flash-001:free"]
        else:
            available_models = ["google/gemini-2.0-flash-001"]
    
    return available_models

def get_deployment_status():
    """Get deployment status information."""
    deployment_env = get_deployment_environment()
    is_hf_spaces = is_huggingface_space()
    
    if is_hf_spaces:
        status = f"🚀 Running in {deployment_env} | Models filtered for cost control ({len(available_models)} available)"
        color = "orange"
    else:
        status = f"💻 Running in {deployment_env} | All models available ({len(available_models)} total)"
        color = "blue"
    
    return status, color

def set_research_goal(
    description: str,
    llm_model: str = None,
    num_hypotheses: int = 3,
    generation_temperature: float = 0.7,
    reflection_temperature: float = 0.5,
    elo_k_factor: int = 32,
    top_k_hypotheses: int = 2,
    provider: str = "openrouter",
    api_key: str = None,
    ollama_url: str = None,
) -> Tuple[str, str]:
    """Set the research goal and initialize the system."""
    global current_research_goal, global_context

    if not description.strip():
        return "❌ Error: Please enter a research goal.", ""

    try:
        current_research_goal = ResearchGoal(
            description=description.strip(),
            constraints={},
            llm_model=llm_model if llm_model and llm_model != "-- 選擇模型 --" else None,
            num_hypotheses=num_hypotheses,
            generation_temperature=generation_temperature,
            reflection_temperature=reflection_temperature,
            elo_k_factor=elo_k_factor,
            top_k_hypotheses=top_k_hypotheses,
            provider=provider or "openrouter",
            api_key=api_key.strip() if api_key and api_key.strip() else None,
            ollama_url=ollama_url.strip() if ollama_url and ollama_url.strip() else None,
        )

        global_context = ContextMemory()

        logger.info(f"Research goal set: {description}")
        logger.info(f"Settings: provider={current_research_goal.provider}, model={current_research_goal.llm_model}, num={current_research_goal.num_hypotheses}")

        status_msg = (
            f"✅ Research goal set successfully!\n\n"
            f"**Goal:** {description}\n"
            f"**Provider:** {current_research_goal.provider}\n"
            f"**Model:** {current_research_goal.llm_model or 'Default'}\n"
            f"**Hypotheses per cycle:** {num_hypotheses}"
        )

        return status_msg, "Ready to run first cycle. Click 'Run Cycle' to begin."

    except Exception as e:
        error_msg = f"❌ Error setting research goal: {str(e)}"
        logger.error(error_msg)
        return error_msg, ""

def run_cycle() -> Tuple[str, str, str]:
    """Run a single research cycle with detailed step logging for debugging."""
    import datetime

    global current_research_goal, global_context, supervisor

    if not current_research_goal:
        return "❌ Error: No research goal set. Please set a research goal first.", "", ""

    # Prepare log file
    log_dir = "results"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(log_dir, f"app_log_{timestamp}.txt")
    with open(log_file, "w") as f:
        f.write(f"LOGGING FOR THIS GOAL: {current_research_goal.description}\n")
        f.write(f"--- Endpoint /run_cycle START ---\n")

    try:
        iteration = global_context.iteration_number + 1
        logger.info(f"Running cycle {iteration}")

        # Run the cycle
        cycle_details = supervisor.run_cycle(current_research_goal, global_context)

        # Log all steps and hypotheses
        steps = cycle_details.get("steps", {})
        with open(log_file, "a") as f:
            for step_name, step_data in steps.items():
                hypos = step_data.get("hypotheses", [])
                f.write(f"Step: {step_name} | {len(hypos)} hypotheses\n")
                for h in hypos:
                    f.write(f"  - ID: {h.get('id')} | Title: {h.get('title')} | Elo: {h.get('elo_score', 'N/A')}\n")

        # Format results for display (also logs final rankings)
        results_html = format_cycle_results(cycle_details, log_file=log_file)

        # Get references
        references_html = get_references_html(cycle_details)

        # Status message
        status_msg = f"✅ Cycle {iteration} completed successfully! Log: {log_file}"

        return status_msg, results_html, references_html

    except Exception as e:
        error_msg = f"❌ Error during cycle execution: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return error_msg, "", ""

def format_cycle_results(cycle_details: Dict, log_file: str = None) -> str:
    """Format cycle results as HTML with expandable sections. Optionally log final rankings to log_file."""
    html = """<style>
    .cycle-results, .cycle-results * { color: #212529 !important; }
    .cycle-results details { margin: 15px 0; border: 1px solid #ddd; border-radius: 8px; padding: 10px; background: #fff; }
    .cycle-results summary { font-weight: bold; font-size: 1.1em; cursor: pointer; padding: 5px; }
    .cycle-results .step-body { margin-top: 10px; padding: 10px; background-color: #f8f9fa; border-radius: 5px; }
    </style>
    <div class="cycle-results">
    """
    html += f"<h2>🔬 Iteration {cycle_details.get('iteration', 'Unknown')}</h2>"
    
    # Process steps in order
    steps = cycle_details.get('steps', {})
    # Display steps in the order they appear in the steps dict (preserves backend execution order)
    for step_name, step_data in steps.items():
        step_title = {
            'generation': '🎯 Generation',
            'reflection': '🔍 Reflection',
            'ranking': '📊 Ranking',
            'evolution': '🧬 Evolution',
            'reflection_evolved': '🔍 Reflection (Evolved)',
            'ranking_final': '📊 Final Ranking',
            'proximity': '🔗 Proximity Analysis',
            'meta_review': '📋 Meta-Review'
        }.get(step_name, step_name.title())
        
        html += f"""
        <details>
            <summary>{step_title}</summary>
            <div class="step-body">
        """
        
        # Step-specific content
        if step_name == 'generation':
            hypotheses = step_data.get('hypotheses', [])
            html += f"<p><strong>Generated {len(hypotheses)} new hypotheses:</strong></p>"
            for i, hypo in enumerate(hypotheses):
                html += f"""
                <div style="border-left: 3px solid #28a745; padding-left: 10px; margin: 10px 0;">
                    <h5>#{i+1}: {hypo.get('title', 'Untitled')} (ID: {hypo.get('id', 'Unknown')})</h5>
                    <p>{hypo.get('text', 'No description')}</p>
                </div>
                """
                
        elif step_name in ['reflection', 'reflection_evolved']:
            hypotheses = step_data.get('hypotheses', [])
            html += f"<p><strong>Reviewed {len(hypotheses)} hypotheses:</strong></p>"
            for hypo in hypotheses:
                html += f"""
                <div style="border-left: 3px solid #17a2b8; padding-left: 10px; margin: 10px 0;">
                    <h5>{hypo.get('title', 'Untitled')} (ID: {hypo.get('id', 'Unknown')})</h5>
                    <p><strong>Novelty:</strong> {hypo.get('novelty_review', 'Not assessed')} | 
                       <strong>Feasibility:</strong> {hypo.get('feasibility_review', 'Not assessed')}</p>
                    {f"<p><strong>Comments:</strong> {hypo.get('comments', 'No comments')}</p>" if hypo.get('comments') else ""}
                </div>
                """
                
        elif step_name.startswith('ranking'):
            hypotheses = step_data.get('hypotheses', [])
            if hypotheses:
                # Sort by Elo score
                sorted_hypotheses = sorted(hypotheses, key=lambda h: h.get('elo_score', 0), reverse=True)
                html += f"<p><strong>Ranking results ({len(hypotheses)} hypotheses):</strong></p>"
                html += "<ol>"
                for hypo in sorted_hypotheses:
                    html += f"""
                    <li style="margin: 5px 0;">
                        <strong>{hypo.get('title', 'Untitled')}</strong> (ID: {hypo.get('id', 'Unknown')}) 
                        - Elo: {hypo.get('elo_score', 0):.2f}
                    </li>
                    """
                html += "</ol>"
                
        elif step_name == 'evolution':
            hypotheses = step_data.get('hypotheses', [])
            html += f"<p><strong>Evolved {len(hypotheses)} new hypotheses by combining top performers:</strong></p>"
            for hypo in hypotheses:
                html += f"""
                <div style="border-left: 3px solid #ffc107; padding-left: 10px; margin: 10px 0;">
                    <h5>{hypo.get('title', 'Untitled')} (ID: {hypo.get('id', 'Unknown')})</h5>
                    <p>{hypo.get('text', 'No description')}</p>
                </div>
                """
                
        elif step_name == 'proximity':
            adjacency_graph = step_data.get('adjacency_graph', {})
            nodes = step_data.get('nodes', [])
            edges = step_data.get('edges', [])
            
            # Debug logging
            logger.info(f"Proximity data - adjacency_graph keys: {list(adjacency_graph.keys()) if adjacency_graph else 'None'}")
            logger.info(f"Proximity data - nodes count: {len(nodes) if nodes else 0}")
            logger.info(f"Proximity data - edges count: {len(edges) if edges else 0}")
            
            if adjacency_graph:
                num_hypotheses = len(adjacency_graph)
                html += f"<p><strong>Similarity Analysis:</strong></p>"
                html += f"<p>Analyzed relationships between {num_hypotheses} hypotheses</p>"
                
                # Calculate and display average similarity
                all_similarities = []
                for hypo_id, connections in adjacency_graph.items():
                    for conn in connections:
                        all_similarities.append(conn.get('similarity', 0))
                
                if all_similarities:
                    avg_sim = sum(all_similarities) / len(all_similarities)
                    html += f"<p>Average similarity: {avg_sim:.3f}</p>"
                    html += f"<p>Total connections analyzed: {len(all_similarities)}</p>"
                
                # Show top similar pairs
                similarity_pairs = []
                for hypo_id, connections in adjacency_graph.items():
                    for conn in connections:
                        similarity_pairs.append((hypo_id, conn.get('other_id'), conn.get('similarity', 0)))
                
                # Sort by similarity and show top 5
                similarity_pairs.sort(key=lambda x: x[2], reverse=True)
                if similarity_pairs:
                    html += "<h6>Top Similar Hypothesis Pairs:</h6><ul>"
                    for i, (id1, id2, sim) in enumerate(similarity_pairs[:5]):
                        html += f"<li>{id1} ↔ {id2}: {sim:.3f}</li>"
                    html += "</ul>"
                else:
                    html += "<p>No proximity data available.</p>"
                    
        elif step_name == 'meta_review':
            # Debug: log the actual meta_review data structure
            import sys
            print("DEBUG: meta_review step_data =", step_data, file=sys.stderr)
            assert isinstance(step_data, dict), "meta_review step_data is not a dict"
            # Accept both direct dict or nested under 'meta_review'
            if "meta_review" in step_data and isinstance(step_data["meta_review"], dict):
                meta_review = step_data["meta_review"]
            else:
                meta_review = step_data
            assert "meta_review_critique" in meta_review, f"meta_review_critique missing in meta_review: {meta_review}"
            assert "research_overview" in meta_review, f"research_overview missing in meta_review: {meta_review}"
            # Critique section
            if meta_review.get('meta_review_critique'):
                html += "<h5>Critique:</h5><ul>"
                for critique in meta_review['meta_review_critique']:
                    html += f"<li>{critique}</li>"
                html += "</ul>"
            # Top ranked hypotheses section
            top_hypos = meta_review.get('research_overview', {}).get('top_ranked_hypotheses', [])
            assert isinstance(top_hypos, list), f"top_ranked_hypotheses is not a list: {top_hypos}"
            if top_hypos:
                html += "<h5>Top Ranked Hypotheses:</h5>"
                for i, hypo in enumerate(top_hypos):
                    html += f"""
                    <div style="border-left: 3px solid #28a745; padding-left: 10px; margin: 10px 0;">
                        <h6>#{i+1}: {hypo.get('title', 'Untitled')}</h6>
                        <p><strong>ID:</strong> {hypo.get('id', 'Unknown')} | 
                           <strong>Elo Score:</strong> {hypo.get('elo_score', 0):.2f}</p>
                        <p><strong>Description:</strong> {hypo.get('text', 'No description')}</p>
                        <p><strong>Novelty:</strong> {hypo.get('novelty_review', 'Not assessed')} | 
                           <strong>Feasibility:</strong> {hypo.get('feasibility_review', 'Not assessed')}</p>
                    </div>
                    """
            # Suggested next steps section
            if meta_review.get('research_overview', {}).get('suggested_next_steps'):
                html += "<h5>Suggested Next Steps:</h5><ul>"
                for step in meta_review['research_overview']['suggested_next_steps']:
                    html += f"<li>{step}</li>"
                html += "</ul>"
        
        # Add timing information if available
        if step_data.get('duration'):
            html += f"<p><em>Duration: {step_data['duration']:.2f}s</em></p>"
            
        html += "</div></details>"
    
    # Final summary section - always expanded
    # Prefer ranking steps, else fallback to step with most hypotheses
    final_hypotheses = []
    final_step = None
    step_order = ['ranking_final', 'ranking2', 'ranking', 'ranking1']
    for step_name in step_order:
        if step_name in steps and steps[step_name].get("hypotheses"):
            final_hypotheses = steps[step_name]["hypotheses"]
            final_step = step_name
            break

    # Fallback: use step with most hypotheses if no ranking step exists
    if not final_hypotheses:
        max_count = 0
        for sname, sdata in steps.items():
            hypos = sdata.get("hypotheses", [])
            if len(hypos) > max_count:
                final_hypotheses = hypos
                final_step = sname
                max_count = len(hypos)

    # Assertions: final list should not be empty and no duplicate IDs (only for ranking steps)
    ranking_steps = ['ranking_final', 'ranking2', 'ranking', 'ranking1']
    if final_hypotheses:
        ids = [h.get('id') for h in final_hypotheses]
        if final_step in ranking_steps:
            assert len(ids) == len(set(ids)), "Duplicate hypothesis IDs found in final rankings!"
        assert len(final_hypotheses) > 0, "Final hypothesis list is empty!"

        # Sort by Elo score if present, else by ID
        if any('elo_score' in h for h in final_hypotheses):
            final_hypotheses = sorted(final_hypotheses, key=lambda h: h.get('elo_score', 0), reverse=True)
        else:
            final_hypotheses = sorted(final_hypotheses, key=lambda h: h.get('id', ''))

        html += """
        <div style="margin: 20px 0; padding: 15px; border: 2px solid #28a745; border-radius: 8px; background-color: #f8fff8;">
            <h3>🏆 Final Rankings - Top Hypotheses</h3>
        """
        if final_step not in ranking_steps:
            html += '<p style="color: #e67e22;">Warning: No ranking step found. Showing hypotheses from the latest available step ("{}"). These may not be ranked.</p>'.format(final_step)

        # Log final rankings if log_file is provided
        if log_file:
            with open(log_file, "a") as f:
                f.write(f"--- Final Rankings Section (step: {final_step}) ---\n")
                for i, hypo in enumerate(final_hypotheses[:10]):
                    f.write(f"  #{i+1}: ID: {hypo.get('id')} | Title: {hypo.get('title')} | Elo: {hypo.get('elo_score', 'N/A')}\n")

        for i, hypo in enumerate(final_hypotheses[:10]):  # Show top 10
            rank_color = "#28a745" if i < 3 else "#17a2b8" if i < 6 else "#6c757d"
            html += f"""
            <div style="border-left: 4px solid {rank_color}; padding: 15px; margin: 10px 0; background-color: white; border-radius: 5px;">
                <h4>#{i+1}: {hypo.get('title', 'Untitled')}</h4>
                <p><strong>ID:</strong> {hypo.get('id', 'Unknown')} | 
                   <strong>Elo Score:</strong> {hypo.get('elo_score', 0):.2f}</p>
                <p><strong>Description:</strong> {hypo.get('text', 'No description')}</p>
                <p><strong>Novelty:</strong> {hypo.get('novelty_review', 'Not assessed')} | 
                   <strong>Feasibility:</strong> {hypo.get('feasibility_review', 'Not assessed')}</p>
            </div>
            """
        
        html += "</div>"
    else:
        html += """
        <div style="margin: 20px 0; padding: 15px; border: 2px solid #e74c3c; border-radius: 8px; background-color: #fff5f5;">
            <h3>🏆 Final Rankings - Top Hypotheses</h3>
            <p style="color: #e74c3c;">No hypotheses available for final ranking. This may indicate an error in the workflow.</p>
        </div>
        """
        # Log missing final rankings if log_file is provided
        if log_file:
            with open(log_file, "a") as f:
                f.write("--- Final Rankings Section: No hypotheses available for final ranking. ---\n")

    html += "</div>"  # close .cycle-results
    return html

def _is_mostly_non_ascii(text: str) -> bool:
    """Returns True if more than half the non-space characters are non-ASCII."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    return sum(1 for c in chars if ord(c) > 127) / len(chars) > 0.5


def _translate_to_arxiv_keywords(text: str) -> str:
    """Uses the current LLM to extract concise English arXiv search keywords."""
    if not current_research_goal:
        return text
    prompt = (
        f"Extract 5-8 concise English keywords suitable for an arXiv academic search "
        f"from the following research goal. Return ONLY the keywords separated by spaces, nothing else.\n\n"
        f"Research goal: {text}"
    )
    result = call_llm(
        prompt,
        temperature=0.1,
        model=current_research_goal.llm_model,
        provider=current_research_goal.provider,
        api_key=current_research_goal.api_key,
    )
    if result.startswith("Error:") or result.startswith("Authentication failed"):
        logger.warning(f"LLM translation for arXiv failed: {result}. Using original text.")
        return text
    keywords = result.strip().replace("\n", " ")
    logger.info(f"arXiv query translated to English: '{keywords}'")
    return keywords


def get_references_html(cycle_details: Dict) -> str:
    """Get references HTML for the cycle. Auto-translates non-English queries via LLM."""
    try:
        if not (current_research_goal and current_research_goal.description):
            return "<p>No research goal set for reference search.</p>"

        query = current_research_goal.description

        # Auto-translate to English if the research goal is non-English
        if _is_mostly_non_ascii(query):
            logger.info("Research goal appears non-English — using LLM to extract English arXiv keywords.")
            query = _translate_to_arxiv_keywords(query)

        arxiv_tool = ArxivSearchTool(max_results=5)
        papers = arxiv_tool.search_papers(query=query, max_results=5, sort_by="relevance")

        if papers:
            html = f"<h3>📚 Related arXiv Papers</h3><p><em>arXiv keywords: \"{query}\"</em></p>"
            for paper in papers:
                html += f"""
                <div style="border: 1px solid #e0e0e0; padding: 15px; margin: 10px 0; border-radius: 8px; background-color: #fafafa;">
                    <h4>{paper.get('title', 'Untitled')}</h4>
                    <p><strong>Authors:</strong> {', '.join(paper.get('authors', [])[:5])}</p>
                    <p><strong>arXiv ID:</strong> {paper.get('arxiv_id', 'Unknown')} |
                       <strong>Published:</strong> {paper.get('published', 'Unknown')}</p>
                    <p><strong>Abstract:</strong> {paper.get('abstract', 'No abstract')[:300]}...</p>
                    <p>
                        <a href="{paper.get('arxiv_url', '#')}" target="_blank">📄 View on arXiv</a> |
                        <a href="{paper.get('pdf_url', '#')}" target="_blank">📁 Download PDF</a>
                    </p>
                </div>
                """
            return html
        else:
            return f"<p>No related arXiv papers found for: \"{query}\"</p>"

    except Exception as e:
        logger.error(f"Error fetching references: {e}")
        return f"<p>Error loading references: {str(e)}</p>"

def create_gradio_interface():
    """Create the Gradio interface."""

    # Fetch OpenRouter models on startup (used as fallback default)
    fetch_available_models()

    # Get deployment status
    status_text, status_color = get_deployment_status()

    PROVIDERS = ["openrouter", "openai", "gemini", "anthropic", "ollama"]
    DEFAULT_PROVIDER = "openrouter"

    _CSS = """
    /* ── 狀態列 ── */
    .status-box { padding: 10px; border-radius: 8px; margin-bottom: 20px; font-weight: bold; }
    .orange { background: #fff3cd !important; border: 1px solid #ffc107; color: #664d03 !important; }
    .blue   { background: #cfe2ff !important; border: 1px solid #84aff0; color: #084298 !important; }

    /* ── 結果 HTML 輸出區：白底深字 ── */
    .cycle-results, .cycle-results * { color: #212529 !important; }

    /* ── 讓 .env 那行 italic 文字顯示為白色（黑底上） ── */
    .provider-box em, .provider-box p { color: #e0e0e0 !important; }
    """

    with gr.Blocks(title="Open AI Co-Scientist - Hypothesis Evolution System") as demo:

        # Header
        gr.Markdown("# 🔬 Open AI Co-Scientist — 研究假設演化系統")
        gr.Markdown("透過多個 AI 代理人，自動生成、審查、排名並演化研究假設。")

        # Deployment status
        gr.HTML(f'<div class="status-box {status_color}">🔧 Deployment Status: {status_text}</div>')

        # Main interface
        with gr.Row():
            # ── Left sidebar: Provider / Model ────────────────────────────
            with gr.Column(scale=1, elem_classes=["provider-box"]):
                gr.Markdown("### 🤖 AI 提供商")

                provider_dropdown = gr.Dropdown(
                    choices=PROVIDERS,
                    value=DEFAULT_PROVIDER,
                    label="Provider",
                )

                model_dropdown = gr.Dropdown(
                    choices=["-- 選擇模型 --"] + available_models,
                    value="-- 選擇模型 --",
                    label="模型",
                    info="留空則使用 config.yaml 的預設模型",
                )

                ollama_url_input = gr.Textbox(
                    label="Ollama URL",
                    value="http://localhost:11434",
                    placeholder="http://localhost:11434",
                    visible=False,
                )

                refresh_models_btn = gr.Button("🔃 重新載入模型清單", size="sm")

                gr.Markdown("_API 金鑰從 `.env` 檔案自動載入。_")

                # ── Provider change: update model list + ollama url visibility ──
                def on_provider_change(provider):
                    models = get_provider_models(provider)
                    return (
                        gr.update(choices=["-- 選擇模型 --"] + models, value="-- 選擇模型 --"),
                        gr.update(visible=provider == "ollama"),
                    )

                provider_dropdown.change(
                    fn=on_provider_change,
                    inputs=[provider_dropdown],
                    outputs=[model_dropdown, ollama_url_input],
                )

                # ── Refresh button: re-fetch model list ──
                def on_refresh_models(provider, ollama_url):
                    models = get_provider_models(
                        provider,
                        ollama_url=ollama_url.strip() if ollama_url else None,
                    )
                    return gr.update(choices=["-- 選擇模型 --"] + models, value="-- 選擇模型 --")

                refresh_models_btn.click(
                    fn=on_refresh_models,
                    inputs=[provider_dropdown, ollama_url_input],
                    outputs=[model_dropdown],
                )

            # ── Centre: Research Goal + Settings ─────────────────────────
            with gr.Column(scale=2):
                research_goal_input = gr.Textbox(
                    label="研究目標",
                    placeholder="輸入你的研究目標（例如：「提升太陽能板效率的新方法」）",
                    lines=3,
                )

                with gr.Accordion("⚙️ 進階設定", open=False):
                    with gr.Row():
                        num_hypotheses = gr.Slider(
                            minimum=1, maximum=10, value=3, step=1,
                            label="每次週期生成假設數量",
                        )
                        top_k_hypotheses = gr.Slider(
                            minimum=2, maximum=5, value=2, step=1,
                            label="演化取前 K 名",
                        )

                    with gr.Row():
                        generation_temp = gr.Slider(
                            minimum=0.1, maximum=1.0, value=0.7, step=0.1,
                            label="生成溫度（越高越有創意）",
                        )
                        reflection_temp = gr.Slider(
                            minimum=0.1, maximum=1.0, value=0.5, step=0.1,
                            label="審查溫度（越低越穩定）",
                        )

                    elo_k_factor = gr.Slider(
                        minimum=1, maximum=100, value=32, step=1,
                        label="Elo K 係數（排名靈敏度）",
                    )

                with gr.Row():
                    run_cycle_btn = gr.Button("🔄 執行週期", variant="primary")

                status_output = gr.Textbox(
                    label="狀態",
                    value="選擇 AI 提供商，輸入研究目標，按下「執行週期」開始。",
                    interactive=False,
                    lines=4,
                )

            # ── Right: Instructions ───────────────────────────────────────
            with gr.Column(scale=1, elem_classes=["instructions-box"]):
                gr.Markdown("""
                ### 📖 使用說明

                1. **選擇 AI 提供商**（左側下拉選單）：
                   OpenRouter / OpenAI / Gemini / Anthropic / Ollama
                2. **選擇模型**（或保持預設，使用 config.yaml 設定）
                3. **設定 API 金鑰**：在專案根目錄的 `.env` 檔案中填入：
                   ```
                   OPENROUTER_API_KEY=...
                   OPENAI_API_KEY=...
                   GEMINI_API_KEY=...
                   ANTHROPIC_API_KEY=...
                   ```
                   Ollama 不需要金鑰。
                4. **輸入研究目標**，按下 **Run Cycle** 開始執行。

                ### 💡 使用技巧
                - 按 **Refresh Model List** 可重新載入模型清單。
                - 生成溫度越高 → 假設越有創意、越多樣。
                - 審查溫度越低 → 評分越穩定一致。
                - 每次週期都會累積之前的假設，排名會越來越精準。
                - 想了解詳細流程，請參閱 `流程說明.txt`。
                """)

        # Results section
        with gr.Row():
            with gr.Column():
                results_output = gr.HTML(
                    label="Results",
                    value="<p>Results will appear here after running cycles.</p>",
                )

        # References section
        with gr.Row():
            with gr.Column():
                references_output = gr.HTML(
                    label="References",
                    value="<p>Related research papers will appear here.</p>",
                )

        # ── Single button: set goal + run cycle ─────────────────────────
        def run_full_cycle(
            research_goal,
            provider,
            llm_model,
            ollama_url,
            num_hypotheses,
            generation_temp,
            reflection_temp,
            elo_k_factor,
            top_k_hypotheses,
        ):
            status_msg, _ = set_research_goal(
                research_goal,
                llm_model,
                num_hypotheses,
                generation_temp,
                reflection_temp,
                elo_k_factor,
                top_k_hypotheses,
                provider=provider,
                api_key=None,  # always read from .env
                ollama_url=ollama_url,
            )
            status, results, references = run_cycle()
            return f"{status_msg}\n\n{status}", results, references

        run_cycle_btn.click(
            fn=run_full_cycle,
            inputs=[
                research_goal_input,
                provider_dropdown,
                model_dropdown,
                ollama_url_input,
                num_hypotheses,
                generation_temp,
                reflection_temp,
                elo_k_factor,
                top_k_hypotheses,
            ],
            outputs=[status_output, results_output, references_output],
        )
        
        # Example inputs
        gr.Examples(
            examples=[
                ["Develop new methods for increasing the efficiency of solar panels"],
                ["Create novel approaches to treat Alzheimer's disease"],
                ["Design sustainable materials for construction"],
                ["Improve machine learning model interpretability"],
                ["Develop new quantum computing algorithms"]
            ],
            inputs=[research_goal_input],
            label="Example Research Goals"
        )

        # GitHub icon and link at the bottom
        gr.HTML(
            '''
            <div style="text-align:center; margin-top: 30px;">
                <a href="https://github.com/chunhualiao/ai-co-scientist" target="_blank" style="text-decoration:none; display:inline-flex; align-items:center; gap:8px;">
                    <svg height="32" width="32" viewBox="0 0 16 16" fill="currentColor" style="vertical-align:middle;">
                        <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                        0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52
                        -.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2
                        -3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64
                        -.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08
                        2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01
                        1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
                    </svg>
                    <span style="font-size: 1.1em; vertical-align:middle;">View on GitHub</span>
                </a>
            </div>
            '''
        )
    
    return demo, _CSS

if __name__ == "__main__":
    # Create and launch the Gradio app
    demo, _css = create_gradio_interface()

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
        css=_css,
    )
