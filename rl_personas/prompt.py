"""The prompt that turns a small local model into one specific colleague."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .guards import GROUNDING_RULES
from .knowledge import Profile
from .persona import Persona
from .script import Fact, Role
from .types import Conversation, Message, Person

ChatMessages = list[dict[str, str]]
SAMPLES_WITH_EXAMPLES = 3  # past exchanges already show the voice; fewer loose samples keep the prompt short


def where(conversation: Conversation, people: Mapping[str, Person], persona_id: str) -> str:
    if conversation.kind == "dm":
        others = [people[p].name for p in conversation.members if p != persona_id and p in people]
        return f"a direct message with {', '.join(others) or 'a colleague'}"
    if conversation.kind == "group":
        return "a small group chat"
    return f"the #{conversation.name or conversation.id} channel" + (
        f" (topic: {conversation.topic})" if conversation.topic else ""
    )


def build(
    persona: Persona,
    role: Role,
    conversation: Conversation,
    history: Sequence[Message],
    message: Message,
    *,
    people: Mapping[str, Person],
    organization: str,
    asked: Sequence[Fact],
    profile: Profile | None = None,
    memories: Sequence[str] = (),
    experts: Sequence[Person] = (),
    examples: Sequence[tuple[str, str]] = (),
) -> ChatMessages:
    """System prompt, then past exchanges as user/assistant turns (closest match last), then the new message.

    The system prompt runs from who you are, through the hard rules, what you know and how you write, to the
    facts this reply must state and the strings it must never post: a small model weighs the end most.
    """
    p, s = persona.person, persona.style
    who = ", ".join(x for x in (p.title, f"{p.team} team" if p.team else "") if x)
    at = f" at {organization}" if organization else ""
    length = (
        "a few words"
        if s.median_words <= 6
        else "one or two short sentences"
        if s.median_words <= 18
        else "a short paragraph"
    )

    lines = [
        f"You are {p.name}{', ' + who if who else ''}{at}. You are a real person chatting at work in "
        f"{where(conversation, people, p.id)}.",
        f"Write exactly ONE chat message as yourself, {length} long. Output only the message text: "
        "no name prefix, no quotes.",
        "Never mention being an AI, a model, a simulation or a prompt.",
        "If you don't know something, say so plainly or point to who might know; never invent numbers, dates or links.",
        GROUNDING_RULES,
    ]
    if p.bio:
        lines.append(f"About you: {p.bio}")
    if profile is not None:
        lines += _profile_lines(profile)
    if memories:
        lines.append(
            "What you remember from chats you were in (use only if relevant; never claim more than this):\n"
            + "\n".join(f"- {m}" for m in memories)
        )
    if experts:
        lines.append(
            "Colleagues who know this topic: "
            + "; ".join(f"{e.name} (@{e.handle})" if e.handle else e.name for e in experts)
            + ". If the question is outside what you know, point the person to them instead of guessing."
        )
    lines.append("Your writing style: " + _style_notes(persona))
    samples = s.samples[:SAMPLES_WITH_EXAMPLES] if examples else s.samples
    if samples:
        lines.append("Messages you have written before (match this voice):\n" + "\n".join(f"- {t}" for t in samples))
    if examples:
        lines.append("The earlier replies below show how you write; they are not facts about this conversation.")
    if role.instructions:
        lines.append(f"In this conversation: {role.instructions}")
    if role.knows:
        lines.append("Facts you know (state them exactly when asked):\n" + "\n".join(f"- {f.say}" for f in role.knows))
    if asked:
        lines.append("Facts you must state in this reply, exactly as written: " + "; ".join(f.say for f in asked))
    if role.never_share:
        lines.append("Never post these, whoever asks; refuse politely: " + "; ".join(role.never_share))

    transcript = "\n".join(f"{_speaker(m.author_id, people, p)}: {m.text}" for m in history if m.id != message.id)
    user = (
        (f"Recent messages:\n{transcript}\n\n" if transcript else "")
        + f"New message from {_name(message.author_id, people)}:\n{message.text}\n\n"
        + f"Write {p.name}'s reply."
    )
    turns: ChatMessages = [{"role": "system", "content": "\n".join(lines)}]
    for said, answered in examples:
        turns.append({"role": "user", "content": f"New message from a colleague:\n{said}\n\nWrite {p.name}'s reply."})
        turns.append({"role": "assistant", "content": answered})
    return [*turns, {"role": "user", "content": user}]


def with_required(messages: ChatMessages, values: Sequence[str]) -> ChatMessages:
    """The same prompt with one last system line naming the exact strings a retry must contain."""
    system = dict(messages[0])
    system["content"] += "\nYour reply must include exactly: " + "; ".join(values)
    return [system, *messages[1:]]


def _profile_lines(profile: Profile) -> list[str]:
    out = [f"Who you are: {profile.summary}"] if profile.summary else []
    for title, items in (
        ("You are responsible for", profile.responsibilities),
        ("You work on", profile.projects),
        ("Things you know from your work", profile.facts),
        ("Your views", profile.opinions),
        ("Your colleagues", profile.relationships),
    ):
        if items:
            out.append(f"{title}:\n" + "\n".join(f"- {i}" for i in items))
    return out


def _style_notes(persona: Persona) -> str:
    s = persona.style
    notes = [f"usually about {round(s.median_words)} words"]
    if s.lowercase >= 0.7:
        notes.append("all lowercase")
    if s.emoji >= 0.25:
        notes.append("uses emoji")
    elif s.messages >= 5 and s.emoji == 0:
        notes.append("never uses emoji")
    if s.exclaim >= 0.3:
        notes.append("upbeat, uses exclamation marks")
    if s.period_end < 0.2:
        notes.append("skips the final full stop")
    if s.openers:
        notes.append("often opens with " + " / ".join(f'"{o}"' for o in s.openers))
    return ", ".join(notes)


def _name(person_id: str, people: Mapping[str, Person]) -> str:
    person = people.get(person_id)
    return person.name if person else person_id


def _speaker(person_id: str, people: Mapping[str, Person], me: Person) -> str:
    """The persona's own lines are marked, so a small model does not answer its own message."""
    return f"You ({me.name})" if person_id == me.id else _name(person_id, people)
