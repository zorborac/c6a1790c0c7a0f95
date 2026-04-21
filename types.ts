// us => NEON

export interfaceMessageOutgoing {
  type: "enter_digits" | "speak_text";
  digits?: string;
  text?: string;
}

// digits: string of digits. When the prompt asks for a value "followed by the pound key," include # at the end.
// text: string, max 256 characters. Some checkpoints require a specific length (e.g. "between X and Y characters" or "exactly N characters"). Wrong length aborts the checkpoint.
// MessageOutgoing must contain one of digits or text

export type MessageIncoming = ChallengeMsg | SuccessMsg | FailureMsg;

export interfaceChallengeMsg {
  type: "challenge";
  message: Fragment[];
}
export interfaceSuccessMsg {
  type: "success";
}

export interfaceFailureMsg {
  type: "error";
  message: "string";
}

export interfaceFragment {
  word: string;
  timestamp: number;
}
