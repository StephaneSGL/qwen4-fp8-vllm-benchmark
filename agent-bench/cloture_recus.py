"""Build a workshop report using only receipts returned by the tools."""
import json


class ClotureRecus:
    def __init__(self, numero, postes_ordonnes, liaison_requise):
        self.numero = numero
        self.postes = tuple(postes_ordonnes)
        if not self.postes or len(set(self.postes)) != len(self.postes):
            raise ValueError("The ordered station list must be nonempty and contain no duplicates")
        self.liaison_requise = liaison_requise
        self.liaison = None
        self.essais = {}
        self.protocole_connu = True

    @classmethod
    def depuis_mission(cls, task):
        """The task instruction and public schemas also contain these three metadata fields."""
        return cls(task.dossier.numero, [poste.identifiant for poste in task.dossier.postes],
                   any(outil['function']['name'] == 'recevoir_liaison' for outil in task.tools))

    def observer(self, nom, arguments, retour):
        if retour.get('ok') is not True:
            return
        if retour.get('error') is not None:
            self.protocole_connu = False
            return
        pv = retour.get('proces_verbal')
        if nom in ('inspecter_poste', 'lire_alarme', 'enregistrer_cycle', 'relever_voies'):
            return
        if nom in ('consigner_routeur', 'affecter_voie'):
            self.liaison = None
            self.essais.clear()
            return
        if nom == 'recevoir_liaison':
            if not self.liaison_requise or retour.get('statut') != 'liaison_recue' or not isinstance(pv, str) or not pv:
                self.protocole_connu = False
                return
            self.liaison = pv
            return
        poste = arguments.get('poste')
        if poste not in self.postes or poste != retour.get('poste'):
            self.protocole_connu = False
            return
        if nom == 'regler_poste' and type(retour.get('modifie')) is bool:
            if retour['modifie']:
                for aval in self.postes[self.postes.index(poste):]:
                    self.essais.pop(aval, None)
        elif nom == 'tester_poste' and retour.get('statut') == 'reception_validee' and isinstance(pv, str) and pv:
            self.essais[poste] = pv
        else:
            self.protocole_connu = False

    def rapport(self):
        """Call after the last action in each batch requested by the model."""
        if not self.protocole_connu or len(self.essais) != len(self.postes) or (self.liaison_requise and not self.liaison):
            return None
        doc = {'dossier':self.numero, 'etat':'valide', 'essais':{n:self.essais[n] for n in self.postes}}
        if self.liaison_requise:
            doc['liaison'] = self.liaison
        return json.dumps(doc, ensure_ascii=False, separators=(',', ':'))
