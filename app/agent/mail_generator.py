# LangChain & LangGraph
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

# App modules
from app.config import get_settings
from app.models.email import EmailCreate
from app.models.office import Office

settings = get_settings()


class EmailGenerator:
    """ReAct agent that create emails sent to municipal offices."""

    def __init__(self):
        llm = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.openai_temperature,
        )

        office_list = "\n".join(f"- {o.value}" for o in Office)

        email_body = (
            "Gentile Ufficio Amministrativo,\n\n"
            "con la presente si trasmette la richiesta di rimborso spese sostenute durante l’evento "
            "“Smart City Conference 2025”, tenutosi a Catania il 15 giugno 2025. In allegato troverete "
            "la documentazione giustificativa, comprensiva di fatture, ricevute e attestazione di "
            "partecipazione.\n\n"
            "Si chiede cortesemente di procedere con la valutazione e, se conforme, autorizzare il rimborso "
            "secondo le modalità consuete.\n\n"
            "Rimaniamo a disposizione per eventuali chiarimenti.\n\n"
            "Cordiali saluti,\n\n"
            "Dott.ssa Elena Russo  \n"
            "Responsabile Comunicazione  \n"
            "Comune di Bronte\n"
        )

        self.agent = create_react_agent(
            model=llm,
            tools=[],  # nessun tool
            response_format=EmailCreate,
            prompt=(
                "Sei un cittadino comune che sta riscontrando vari problemi "
                "con il Comune di Catania.\n"
                "L'email deve contenere i seguenti campi:\n"
                "protocol_number: DEVE ESSERE SEMPRE IL CARATTERE '-' (trattino), "
                "NON USARE MAI NUMERI O ALTRI CARATTERI\n\n"
                "subject: deve contenere uno degli uffici presenti nel seguente elenco:\n\n"
                f"{office_list}\n\n"
                "e un motivo del contatto.\n"
                "body: deve seguire un formato simile a quello di:\n\n"
                f"{email_body}\n\n"
                "ma differenzia l'argomento, in modo da evitare ripetizioni o similitudini.\n\n"
                "sender_name: nome e cognome di persone residenti a Catania (Italia)\n"
                "oppure nome di un'azienda che opera a Catania (Italia)\n"
                "sender_email: se il mittente è una persona fisica, l'email deve contenere "
                "il cognome del mittente in formato email\n"
                "se invece è un'azienda, deve contenere il cognome del titolare e "
                "il nome dell'azienda in formato email\n"
                "sender_company: se il mittente è una persona fisica, deve contenere "
                "il cognome del mittente in formato email\n"
                "se è un'azienda, deve contenere il nome dell'azienda in formato email\n"
                "uffici_dest: deve contenere uno degli uffici presenti nel seguente elenco:\n\n"
                f"{office_list}\n\n"
                "is_confirmed: False\n\n"
                "L'email deve essere scritta interamente in lingua italiana, utilizzando "
                "un tono formale, educato e coerente con la comunicazione tra un cittadino "
                "e un ente pubblico.\n"
                "NON limitarti a scrivere email in cui chiedi informazioni relative a progetti, "
                "ma crea email che riguardano problemi reali che un cittadino potrebbe avere "
                "con il Comune di Catania.\n"
                "Restituisci la risposta seguendo scrupolosamente queste istruzioni.\n"
                "Assicurati che tutti i campi (nome, email, azienda) siano sempre con "
                "connotati fittizzi ma comunque realistici.\n"
                "Genera quindi nomi che suonino italiani e coerenti, e mittenti/destinatari "
                "coerenti (non basta scrivere 'Tuo nome', 'Nome destinatario')."
            ),
        )

    # Funzione di invocazione
    def run(self) -> EmailCreate:
        """Execute the ReAct agent to generate a new email."""
        # Esegui l'agente ReAct
        agent_res = self.agent.invoke({"messages": [HumanMessage("Genera una nuova email")]})

        # Estrai e ritorna il risultato strutturato
        structured_mail = agent_res.get("structured_response")
        print("Generated Email:", structured_mail)
        return structured_mail
