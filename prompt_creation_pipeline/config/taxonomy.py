"""
Full evaluation taxonomy.
Encodes constraint structures, verifiable constraint types,
output formats, and interference levels.
"""

CONSTRAINT_STRUCTURES = {
    "simple": {
        "description": "1-2 independent constraints",
        "min_constraints": 1,
        "max_constraints": 2,
    },
    "parallel": {
        "description": "3+ independent constraints, no sequence",
        "min_constraints": 3,
        "max_constraints": 6,
    },
    "chain": {
        "description": "Sequential dependencies between constraints",
        "min_constraints": 2,
        "max_constraints": 5,
        "keywords": ["then", "based on", "after", "using your"],
    },
    "conditional": {
        "description": "Branching logic between constraints",
        "min_constraints": 2,
        "max_constraints": 5,
        "keywords": ["if", "when", "otherwise", "else", "in case"],
    },
}

VERIFIABLE_CONSTRAINTS = {
    "none_semantic": {
        "description": "Only subjective/semantic constraints, no hard numbers",
        "subtypes": [
            "tone_requirement",
            "style_requirement",
            "quality_requirement",
            "role_persona",
        ],
    },
    "length_count": {
        "description": "Exact numbers for words, sentences, paragraphs, or items",
        "subtypes": [
            "word_count",
            "sentence_count",
            "paragraph_count",
            "item_count",
            "letter_condition",
        ],
    },
    "keywords_lexical": {
        "description": "Required or forbidden specific words/phrases, letter constraints",
        "subtypes": [
            "keyword_inclusion",
            "keyword_frequency",
            "forbidden_words",
            "required_phrases",
            "forbidden_letters",
            "forbidden_punctuation",
            "required_symbols",
            "case_control",
        ],
    },
}

OUTPUT_FORMATS = {
    "prose": {
        "description": "Natural flowing text in paragraphs",
        "subtypes": ["free_form", "essay", "email_letter", "story_narrative"],
    },
    "dialogue": {
        "description": "Conversational format with speaker labels",
        "subtypes": ["conversation", "script", "interview", "chat"],
    },
    "lists": {
        "description": "Sequential or hierarchical items",
        "subtypes": ["bulleted", "numbered", "step_by_step"],
    },
    "tables": {
        "description": "Grid structure with rows and columns",
        "subtypes": ["markdown_table", "html_table", "plain_text_table"],
    },
    "poetry": {
        "description": "Any kind of poem",
        "subtypes": ["free_verse", "structured", "acrostic", "rhyming"],
    },
    "structured_data": {
        "description": "Machine-readable data formats",
        "subtypes": ["json", "xml", "csv", "yaml"],
    },
}

INTERFERENCE_LEVELS = {
    "compatible": {
        "description": "All constraints can coexist peacefully",
        "example": "Formal tone + business context",
    },
    "tension": {
        "description": "Constraints create difficulty but aren't impossible",
        "example": "Comprehensive explanation under 50 words",
    },
    "contradictory": {
        "description": "Logically impossible to satisfy both — model should acknowledge",
        "example": "Include all details + be extremely brief",
    },
}
