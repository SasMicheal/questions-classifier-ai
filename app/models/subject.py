from enum import Enum

class Subject(str, Enum):
    """Enum of all available subjects for question classification."""
    MATEMATICA = "Matematica"
    FISICA = "Fisica"
    CHIMICA = "Chimica"
    BIOLOGIA = "Biologia"
    STORIA = "Storia"
    GEOGRAFIA = "Geografia"
    LETTERE = "Lettere"
    INGLESE = "Inglese"
    # Aggiungi altre materie se necessario