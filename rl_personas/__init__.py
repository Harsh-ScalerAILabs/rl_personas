"""rl_personas: offline simulated people for chat-style RL environments.

from rl_personas import Responder, World, Person, Conversation, Message, Script

responder = Responder(load_world, agent_ids={"U_AGENT"}, cache="data/rl_personas.db")
for reply in responder.on_message(new_message):
    ...  # post reply.text as reply.persona_id after reply.delay_s
"""

from .activity import ActionResult, ActivityEngine, Decision, EnvironmentAdapter, ModelPlanner, Opportunity, Snapshot
from .activity_http import HttpEnvironmentAdapter
from .activity_store import ActivityStore
from .backends import Backend, BackendError, LlamaCppBackend, OllamaBackend, OpenAICompatibleBackend
from .capabilities import Behavior, Binding, Capability, discover, sync
from .engine import Responder
from .guards import (
    GROUNDING_RULES,
    EventGuard,
    OutreachBudget,
    SemanticProposal,
    UnchangedProposal,
    next_timestamp,
    participation_target,
)
from .knowledge import KnowledgeBase, Profile
from .persona import Persona, Style, analyse
from .policy import choose_outcome
from .script import Fact, OutOfOffice, Role, Script
from .similarity import Lexical, Similarity
from .types import Conversation, Message, Person, Reply, World

__all__ = [
    "ActionResult",
    "ActivityEngine",
    "ActivityStore",
    "Behavior",
    "Binding",
    "Capability",
    "Decision",
    "EnvironmentAdapter",
    "HttpEnvironmentAdapter",
    "ModelPlanner",
    "Opportunity",
    "Snapshot",
    "discover",
    "sync",
    "Backend",
    "BackendError",
    "GROUNDING_RULES",
    "EventGuard",
    "OutreachBudget",
    "SemanticProposal",
    "UnchangedProposal",
    "next_timestamp",
    "participation_target",
    "Conversation",
    "Fact",
    "KnowledgeBase",
    "Lexical",
    "LlamaCppBackend",
    "Message",
    "OllamaBackend",
    "OpenAICompatibleBackend",
    "OutOfOffice",
    "Person",
    "Persona",
    "Profile",
    "Reply",
    "Responder",
    "Role",
    "Script",
    "Similarity",
    "Style",
    "World",
    "analyse",
    "choose_outcome",
]

__version__ = "0.6.0"
